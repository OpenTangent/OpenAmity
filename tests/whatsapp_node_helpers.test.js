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

test('browserSerializeMessage surfaces message reactions with resolved sender labels', async () => {
    const mockWindow = {
        WPP: {
            conn: {
                getMyUserId: () => ({ _serialized: '27820000000@c.us' }),
                getMyUserLid: () => ({ _serialized: '111111@lid' }),
            },
            contact: {
                getPnLidEntry: async (sid) => {
                    if (sid === '27821111111@c.us') return { contact: { name: 'Alice' } };
                    if (sid === '222222@lid') return { contact: { pushname: 'Bob' } };
                    return null;
                },
                get: async (sid) => {
                    if (sid === '27823333333@c.us') return { shortName: 'Carol' };
                    return null;
                },
            },
            chat: {
                getReactions: async (msgId) => {
                    assert.equal(msgId, 'false_123@g.us_MSG999');
                    return {
                        reactionByMe: { reactionText: '🎯', senderUserJid: '27820000000@c.us' },
                        reactions: [
                            {
                                aggregateEmoji: '👍',
                                hasReactionByMe: false,
                                senders: [
                                    { reactionText: '👍', sender: { _serialized: '27821111111@c.us' } },
                                    { reactionText: '👍', sender: { _serialized: '222222@lid' } },
                                    { reactionText: '', sender: { _serialized: '27829999999@c.us' } },
                                ],
                            },
                            {
                                aggregateEmoji: '❤️',
                                hasReactionByMe: false,
                                senders: [
                                    { reactionText: '❤️', sender: { _serialized: '27823333333@c.us' } },
                                ],
                            },
                        ],
                    };
                },
            },
        },
    };

    const ctx = loadBrowserHelper(bridge.browserSerializeMessage, { window: mockWindow });
    const serialized = await ctx.serializeMsgInBrowser(
        {
            id: { _serialized: 'false_123@g.us_MSG999', fromMe: false },
            chatId: { _serialized: '123@g.us' },
            from: { _serialized: '123@g.us' },
            author: { _serialized: '27821111111@c.us' },
            notifyName: 'Alice',
            type: 'chat',
            body: 'Great insight!',
            t: 1776158101,
        },
        { id: { _serialized: '123@g.us' }, name: 'Project Team' }
    );

    assert.equal(Array.isArray(serialized.reactions), true);
    assert.equal(serialized.reactions.length, 3);
    const reactionsPlain = JSON.parse(JSON.stringify(serialized.reactions));
    const byEmoji = new Map(reactionsPlain.map((r) => [r.emoji, r]));
    assert.deepEqual(byEmoji.get('👍'), {
        emoji: '👍',
        senders: ['Alice', 'Bob'],
        hasReactionByMe: false,
        count: 2,
    });
    assert.deepEqual(byEmoji.get('❤️'), {
        emoji: '❤️',
        senders: ['Carol'],
        hasReactionByMe: false,
        count: 1,
    });
    assert.deepEqual(byEmoji.get('🎯'), {
        emoji: '🎯',
        senders: ['You'],
        hasReactionByMe: true,
        count: 1,
    });
});

test('browserSerializeMessage does not fabricate Date.now() when timestamp is missing', async () => {
    const mockWindow = { WPP: { conn: {}, contact: {}, chat: {} } };
    const ctx = loadBrowserHelper(bridge.browserSerializeMessage, { window: mockWindow });

    const missingTs = await ctx.serializeMsgInBrowser(
        {
            id: { _serialized: 'false_100000000000105@lid_MSG1', fromMe: false },
            chatId: { _serialized: '100000000000105@lid' },
            from: { _serialized: '100000000000105@lid' },
            type: 'chat',
            body: 'What are the pricing?',
        },
        { id: { _serialized: '100000000000105@lid' }, name: 'Taylor' }
    );
    assert.equal(missingTs.timestamp, null);

    const fromFallbackField = await ctx.serializeMsgInBrowser(
        {
            id: { _serialized: 'false_100000000000105@lid_MSG2', fromMe: false },
            chatId: { _serialized: '100000000000105@lid' },
            from: { _serialized: '100000000000105@lid' },
            __x_t: 1796815000,
            type: 'chat',
            body: 'Has __x_t',
        },
        { id: { _serialized: '100000000000105@lid' }, name: 'Taylor' }
    );
    assert.equal(fromFallbackField.timestamp, 1796815000);
});

test('browserResolveTarget maps @c.us/phone/name targets to existing @lid chats and prefers active chats over non-chat contacts', async () => {
    const chats = [
        { id: { _serialized: '100000000000102@lid', user: '100000000000102' }, name: '100000000000102', t: 1797325000 },
        { id: { _serialized: '100000000000101@lid', user: '100000000000101' }, name: '100000000000101', t: 1797320867 },
        { id: { _serialized: '120363000000000002@g.us', user: '120363000000000002' }, name: 'Research Guild', t: 1797324000 },
    ];
    const chatMap = new Map(chats.map((c) => [c.id._serialized, c]));

    const mockWindow = {
        WPP: {
            chat: {
                get: async (cid) => chatMap.get(typeof cid === 'string' ? cid : (cid && cid._serialized)) || null,
                list: async () => chats,
            },
            contact: {
                list: async () => [
                    // Empty user contact (regression guard for cleanInput.endsWith(''))
                    { id: { _serialized: 'broken@c.us', user: '' }, name: 'Broken' },
                    // Group member named exact "Jordan" with NO DM chat
                    { id: { _serialized: '100000000000109@lid', user: '100000000000109' }, pushname: 'Jordan' },
                    // Actual Jordan Taylor with an active @lid DM chat
                    { id: { _serialized: '100000000000101@lid', user: '100000000000101' }, name: 'Jordan Taylor', phoneNumber: { user: '27820000101' } },
                    // Alex stored in contacts under @c.us while actual chat is @lid
                    { id: { _serialized: '27820000102@c.us', user: '27820000102' }, pushname: 'Alex' },
                ],
                getPnLidEntry: async (id) => {
                    if (id === '27820000102@c.us' || id === '100000000000102@lid') {
                        return {
                            lid: { id: '100000000000102', server: 'lid', _serialized: '100000000000102@lid' },
                            phoneNumber: { id: '27820000102', server: 'c.us', _serialized: '27820000102@c.us' },
                        };
                    }
                    if (id === '27820000101@c.us' || id === '100000000000101@lid') {
                        return {
                            lid: { id: '100000000000101', server: 'lid', _serialized: '100000000000101@lid' },
                            phoneNumber: { id: '27820000101', server: 'c.us', _serialized: '27820000101@c.us' },
                        };
                    }
                    return null;
                },
                queryExists: async (wid) => {
                    if (wid === '27820000999@c.us') {
                        return { wid: { _serialized: '27820000999@c.us' } };
                    }
                    return null;
                },
            },
        },
    };

    const ctx = loadBrowserHelper(bridge.browserResolveTarget, { window: mockWindow });

    // 1. Alex phone number resolves directly to existing @lid chat (not @c.us)
    assert.equal(await ctx.resolveTargetInBrowser('+27 82 000 0102'), '100000000000102@lid');
    assert.equal(await ctx.resolveTargetInBrowser('27820000102'), '100000000000102@lid');
    assert.equal(await ctx.resolveTargetInBrowser('27820000102@c.us'), '100000000000102@lid');
    assert.equal(await ctx.resolveTargetInBrowser('27820000102@s.whatsapp.net'), '100000000000102@lid');

    // 2. Explicit @lid passes through intact (not mangled into @c.us)
    assert.equal(await ctx.resolveTargetInBrowser('100000000000102@lid'), '100000000000102@lid');

    // 3. Alex by name resolves to existing @lid chat via getPnLidEntry
    assert.equal(await ctx.resolveTargetInBrowser('Alex'), '100000000000102@lid');

    // 4. "Jordan" prefers Jordan Taylor's existing DM chat over exact-pushname group member with no chat
    assert.equal(await ctx.resolveTargetInBrowser('Jordan'), '100000000000101@lid');

    // 5. Group lookup by name
    assert.equal(await ctx.resolveTargetInBrowser('Research Guild'), '120363000000000002@g.us');

    // 6. Brand-new phone number with no existing chat still resolves for /send
    assert.equal(await ctx.resolveTargetInBrowser('0820000999'), '27820000999@c.us');
    assert.equal(await ctx.resolveExistingChatIdInBrowser('27820000999@c.us'), null);
});

test('WS5-01: loopback Host/Origin/Bearer auth middleware and bridge hardening', async () => {
    const fs = require('node:fs');
    const path = require('node:path');
    const http = require('node:http');
    const express = require(path.join(__dirname, '..', 'src', 'tools', 'whatsapp_node', 'node_modules', 'express'));

    // 1. Host validation
    assert.equal(bridge.isAllowedLoopbackHost('localhost:3000', 3000), true);
    assert.equal(bridge.isAllowedLoopbackHost('127.0.0.1:3000', 3000), true);
    assert.equal(bridge.isAllowedLoopbackHost('[::1]:3000', 3000), true);
    assert.equal(bridge.isAllowedLoopbackHost('localhost', 3000), true);
    assert.equal(bridge.isAllowedLoopbackHost('localhost:9999', 3000), false);
    assert.equal(bridge.isAllowedLoopbackHost('evil.com:3000', 3000), false);
    assert.equal(bridge.isAllowedLoopbackHost('192.168.1.5:3000', 3000), false);
    assert.equal(bridge.isAllowedLoopbackHost('', 3000), false);

    // 2. Origin validation
    assert.equal(bridge.isAllowedLoopbackOrigin(undefined), true);
    assert.equal(bridge.isAllowedLoopbackOrigin(''), true);
    assert.equal(bridge.isAllowedLoopbackOrigin('http://localhost:3000'), true);
    assert.equal(bridge.isAllowedLoopbackOrigin('http://127.0.0.1:3000'), true);
    assert.equal(bridge.isAllowedLoopbackOrigin('https://evil.example'), false);
    assert.equal(bridge.isAllowedLoopbackOrigin('null'), false);

    // 3. Constant-time bearer token verification
    const secret = 's3cr3t-per-launch-token-1234567890';
    assert.equal(bridge.verifyBearerToken(`Bearer ${secret}`, secret), true);
    assert.equal(bridge.verifyBearerToken(`bearer ${secret}`, secret), true);
    assert.equal(bridge.verifyBearerToken('Bearer wrong', secret), false);
    assert.equal(bridge.verifyBearerToken(secret, secret), false);
    assert.equal(bridge.verifyBearerToken('', secret), false);
    assert.equal(bridge.verifyBearerToken(`Bearer ${secret}`, ''), false);

    // 4. Live HTTP middleware tests on 127.0.0.1 ephemeral port
    let activeToken = secret;
    const testApp = express();
    testApp.use(bridge.createAuthMiddleware(() => activeToken, 0));
    testApp.get('/status', (req, res) => res.json({ ok: true }));

    const srv = await new Promise((resolve) => {
        const s = testApp.listen(0, '127.0.0.1', () => resolve(s));
    });
    const addr = srv.address();

    function reqJson(reqPath, headers = {}) {
        return new Promise((resolve, reject) => {
            const req = http.request(
                { host: '127.0.0.1', port: addr.port, path: reqPath, method: 'GET', headers },
                (res) => {
                    let body = '';
                    res.on('data', (chunk) => { body += chunk; });
                    res.on('end', () => resolve({ status: res.statusCode, body }));
                }
            );
            req.on('error', reject);
            req.end();
        });
    }

    try {
        // Missing token -> 401
        const noAuth = await reqJson('/status');
        assert.equal(noAuth.status, 401);

        // Wrong token -> 401
        const badAuth = await reqJson('/status', { Authorization: 'Bearer nope' });
        assert.equal(badAuth.status, 401);

        // Non-loopback Host -> 403 (DNS rebinding guard)
        const badHost = await reqJson('/status', {
            Host: 'attacker.example:3000',
            Authorization: `Bearer ${secret}`,
        });
        assert.equal(badHost.status, 403);

        // Cross-origin Origin -> 403
        const badOrigin = await reqJson('/status', {
            Origin: 'https://evil.example',
            Authorization: `Bearer ${secret}`,
        });
        assert.equal(badOrigin.status, 403);

        // Unset token -> 503 fail-closed
        activeToken = '';
        const noTokenConfigured = await reqJson('/status', {
            Authorization: `Bearer ${secret}`,
        });
        assert.equal(noTokenConfigured.status, 503);

        // Valid token -> 200
        activeToken = secret;
        const okRes = await reqJson('/status', {
            Authorization: `Bearer ${secret}`,
        });
        assert.equal(okRes.status, 200);
        assert.deepEqual(JSON.parse(okRes.body), { ok: true });
    } finally {
        await new Promise((resolve) => srv.close(resolve));
    }

    // 5. Static hardening invariants on server.js
    const serverSrc = fs.readFileSync(
        path.join(__dirname, '..', 'src', 'tools', 'whatsapp_node', 'server.js'),
        'utf8'
    );
    assert.equal(/app\.post\(\s*['"]\/eval['"]/.test(serverSrc), false, '/eval route must be removed');
    assert.equal(serverSrc.includes('--disable-web-security'), false, '--disable-web-security must be removed');
    assert.equal(serverSrc.includes('setBypassCSP(true)'), false, 'setBypassCSP(true) must be removed');
    assert.equal(serverSrc.includes('IsolateOrigins'), false, 'site-per-process bypass must be removed');
    assert.match(serverSrc, /app\.listen\(\s*port\s*,\s*['"]127\.0\.0\.1['"]/, 'must bind strictly to 127.0.0.1');
});
