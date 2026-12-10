'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');

const bridge = require('../src/tools/whatsapp_node/server.js');

function loadBrowserHelper(scriptText, extraGlobals = {}) {
    const sandbox = {
        window: extraGlobals.window || {},
        console,
        Set,
        Map,
        RegExp,
        Array,
        Object,
        String,
        Number,
        Boolean,
        Date,
        JSON,
        ...extraGlobals,
    };
    vm.createContext(sandbox);
    vm.runInContext(scriptText, sandbox);
    return sandbox;
}

test('sanitizeVisibleUnreadFilterPayload normalizes malformed and mixed inputs', () => {
    const clean = bridge.sanitizeVisibleUnreadFilterPayload({
        chatIds: [' 123@c.us ', '', null, 456],
        msgIds: 'not-an-array',
        stanzaIds: ['  STANZA1  ', undefined],
        hasUntracked: 1,
    });
    assert.deepEqual(clean, {
        chatIds: ['123@c.us', '456'],
        msgIds: [],
        stanzaIds: ['STANZA1'],
        hasUntracked: true,
    });

    assert.deepEqual(bridge.sanitizeVisibleUnreadFilterPayload(null), {
        chatIds: [],
        msgIds: [],
        stanzaIds: [],
        hasUntracked: false,
    });
});

test('parseBase64DataUrl parses standard, parameterized, and raw base64 payloads', () => {
    assert.deepEqual(
        bridge.parseBase64DataUrl('data:image/png;base64,iVBORw0KGgo='),
        { mimeType: 'image/png', rawBase64: 'iVBORw0KGgo=' }
    );
    assert.deepEqual(
        bridge.parseBase64DataUrl('data:audio/ogg; codecs=opus;base64,T2dnUw=='),
        { mimeType: 'audio/ogg', rawBase64: 'T2dnUw==' }
    );
    assert.deepEqual(
        bridge.parseBase64DataUrl('SGVsbG8='),
        { mimeType: 'application/octet-stream', rawBase64: 'SGVsbG8=' }
    );
});

test('detectMediaFromBuffer detects PNG, JPEG, PDF, and OGG from magic bytes', () => {
    const png = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00]);
    assert.equal(bridge.detectMediaFromBuffer(png, 'application/octet-stream', 'blob.bin').mimeType, 'image/png');

    const jpg = Buffer.from([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10]);
    assert.equal(bridge.detectMediaFromBuffer(jpg, '', '').mimeType, 'image/jpeg');

    const pdf = Buffer.from('%PDF-1.7\n1 0 obj\n', 'ascii');
    assert.equal(bridge.detectMediaFromBuffer(pdf, '', '').mimeType, 'application/pdf');

    const ogg = Buffer.from('OggS\x00\x02\x00\x00', 'binary');
    const oggRes = bridge.detectMediaFromBuffer(ogg, '', 'voice.bin');
    assert.match(oggRes.mimeType, /ogg/);
});

test('browserMentionHelper normalizes JIDs and detects JID, reply, @everyone, and handle mentions', async () => {
    const mockWindow = {
        WPP: {
            conn: {
                getMyUserId: () => ({ _serialized: '27821234567@c.us', user: '27821234567' }),
                getMyDeviceId: () => ({ _serialized: '27821234567:12@c.us', user: '27821234567' }),
            },
            webpack: {
                findModule: () => null,
            },
        },
    };
    const ctx = loadBrowserHelper(bridge.browserMentionHelper, { window: mockWindow });

    assert.equal(ctx.normalizeJidInBrowser('27821234567:12@s.whatsapp.net'), '27821234567@c.us');
    assert.equal(ctx.normalizeJidInBrowser({ _serialized: '999888:4@lid' }), '999888@lid');
    assert.equal(ctx.extractJidUserInBrowser('27821234567:12@c.us'), '27821234567');
    assert.equal(ctx.escapeRegExpInBrowser('a+b.(c)'), 'a\\+b\\.\\(c\\)');

    // Media message with caption vs base64 thumbnail body (must NOT match @Amity inside base64 body!)
    const imgMsg = { type: 'image', body: '/9j/4AAQSkZJRgABAQAAAQABAAD/' + 'A'.repeat(120), caption: 'Hey @Amity check this' };
    assert.equal(ctx.extractMessageTextFieldInBrowser(imgMsg, 'caption'), 'Hey @Amity check this');
    const imgBase64Only = { type: 'image', body: '/9j/4AAQ@Amity' + 'A'.repeat(120), caption: '' };
    const resBase64Only = await ctx.detectMessageMentionInBrowser(imgBase64Only, 'Amity');
    assert.equal(resBase64Only.mentioned, false);

    // 1. Direct JID mention in mentionedJidList
    const resJid = await ctx.detectMessageMentionInBrowser(
        { type: 'chat', body: 'hi', mentionedJidList: ['27821234567:0@s.whatsapp.net'] },
        'Amity'
    );
    assert.equal(resJid.mentioned, true);
    assert.equal(resJid.reason, 'jid');

    // 2. Quoted reply to own message
    const resReply = await ctx.detectMessageMentionInBrowser(
        { type: 'chat', body: 'agree', quotedMsg: { fromMe: true } },
        'Amity'
    );
    assert.equal(resReply.mentioned, true);
    assert.match(resReply.reason, /quoted/i);

    // 3. @everyone via nonJidMentions bitmask (bit 0)
    const resAll = await ctx.detectMessageMentionInBrowser(
        { type: 'chat', body: '@everyone meeting now', nonJidMentions: 1 },
        'Amity'
    );
    assert.equal(resAll.mentioned, true);
    assert.equal(resAll.reason, 'mention_all');

    // 4. Text handle @Amity match (and caption match)
    const resHandle = await ctx.detectMessageMentionInBrowser(imgMsg, 'Amity');
    assert.equal(resHandle.mentioned, true);

    // 5. Unrelated group message -> mentioned=false
    const resNone = await ctx.detectMessageMentionInBrowser(
        { type: 'chat', body: 'Hello Alice and Bob' },
        'Amity'
    );
    assert.equal(resNone.mentioned, false);
});

test('browserMessageVisibilityHelper filters system/revoked events and counts visible unreads', async () => {
    const visibleChatMsg = {
        id: { _serialized: 'false_2782111@c.us_STANZA101', id: 'STANZA101', fromMe: false },
        fromMe: false,
        type: 'chat',
        body: 'Actual hello message',
        t: 1700000001,
    };
    const revokedMsg = {
        id: { _serialized: 'false_2782111@c.us_STANZA102', id: 'STANZA102', fromMe: false },
        fromMe: false,
        type: 'revoked',
        body: '',
        t: 1700000002,
    };
    const mockWindow = {
        WPP: {
            chat: {
                list: async () => [
                    { id: { _serialized: '2782111@c.us' }, unreadCount: 1 },
                    { id: { _serialized: 'status@broadcast' }, unreadCount: 3 },
                ],
                getMessages: async (cid) => (((cid && cid._serialized) || cid) === '2782111@c.us' ? [visibleChatMsg, revokedMsg] : []),
            },
        },
    };
    const ctx = loadBrowserHelper(bridge.browserMessageVisibilityHelper, { window: mockWindow });

    assert.equal(ctx.extractStanzaIdInBrowser('false_2782111@c.us_STANZA101'), 'STANZA101');
    assert.equal(ctx.isVisibleUserMessageInBrowser(visibleChatMsg), true);
    assert.equal(ctx.isVisibleUserMessageInBrowser(revokedMsg), false);
    assert.equal(ctx.isVisibleUserMessageInBrowser({ type: 'gp2', body: 'added' }), false);
    assert.equal(ctx.isVisibleUserMessageInBrowser({ type: 'e2e_notification', body: '' }), false);
    assert.equal(ctx.isVisibleUserMessageInBrowser({ type: 'reaction', body: '👍' }), false);
    assert.equal(ctx.isVisibleUserMessageInBrowser({ type: 'ciphertext', body: '' }), false);
    assert.equal(ctx.isVisibleUserMessageInBrowser({ type: 'chat', body: '   ' }), false);
    assert.equal(ctx.isVisibleUserMessageInBrowser({ type: 'ptt', body: '' }), true);
    assert.equal(ctx.isVisibleUserMessageInBrowser({ type: 'location', lat: -33.9, lng: 18.4 }), true);

    // Tracked unread store record -> remove -> clear lifecycle
    ctx.recordTrackedVisibleUnreadInBrowser(['2782111@c.us'], 'false_2782111@c.us_STANZA101', 'STANZA101');
    const counts = await ctx.countVisibleUnreadInBrowser({
        chatIds: ['2782111@c.us'],
        msgIds: ['false_2782111@c.us_STANZA101'],
        stanzaIds: ['STANZA101'],
        hasUntracked: false,
    });
    assert.ok(counts.visibleCount >= 1);

    ctx.removeTrackedVisibleUnreadInBrowser('false_2782111@c.us_STANZA101', 'STANZA101');
    ctx.clearTrackedVisibleUnreadForChatInBrowser('2782111@c.us');
});
