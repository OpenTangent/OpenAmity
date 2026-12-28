const express = require('express');
const puppeteer = (require.main === module) ? require('puppeteer') : null;
const qrcode = require('qrcode-terminal');
const crypto = require('crypto');
const fs = require('fs');
const path = require('path');
const multer = require('multer');
const { detectMediaFromBuffer } = require('./media_detect');

const app = express();
const port = parseInt(process.env.WHATSAPP_PORT || process.env.PORT, 10) || 3000;
const bridgeAuthToken = (process.env.WA_BRIDGE_AUTH_TOKEN || '').trim();
const expectedWaJsSha256 = (process.env.WA_JS_EXPECTED_SHA256 || '').trim().toLowerCase();

function isAllowedLoopbackHost(hostHeader, listenPort) {
    if (typeof hostHeader !== 'string') return false;
    const trimmed = hostHeader.trim().toLowerCase();
    if (!trimmed) return false;

    let hostname = '';
    let hostPort = null;
    if (trimmed.startsWith('[')) {
        const closeIdx = trimmed.indexOf(']');
        if (closeIdx === -1) return false;
        hostname = trimmed.slice(0, closeIdx + 1);
        const rest = trimmed.slice(closeIdx + 1);
        if (rest) {
            if (!rest.startsWith(':')) return false;
            hostPort = rest.slice(1);
        }
    } else {
        const parts = trimmed.split(':');
        if (parts.length > 2) return false;
        hostname = parts[0];
        if (parts.length === 2) {
            hostPort = parts[1];
        }
    }

    if (hostname !== 'localhost' && hostname !== '127.0.0.1' && hostname !== '[::1]') {
        return false;
    }

    if (hostPort !== null) {
        if (!/^\d+$/.test(hostPort)) return false;
        const parsedPort = parseInt(hostPort, 10);
        if (parsedPort < 1 || parsedPort > 65535) return false;
        if (typeof listenPort === 'number' && listenPort > 0 && parsedPort !== listenPort) {
            return false;
        }
    }
    return true;
}

function isAllowedLoopbackOrigin(originHeader) {
    if (originHeader === undefined || originHeader === null || originHeader === '') {
        return true;
    }
    if (typeof originHeader !== 'string') return false;
    try {
        const parsed = new URL(originHeader.trim());
        if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
            return false;
        }
        const host = parsed.hostname.toLowerCase();
        return host === 'localhost' || host === '127.0.0.1' || host === '::1' || host === '[::1]';
    } catch (e) {
        return false;
    }
}

function verifyBearerToken(authHeader, expectedToken) {
    if (typeof authHeader !== 'string' || typeof expectedToken !== 'string' || !expectedToken) {
        return false;
    }
    const match = authHeader.match(/^Bearer\s+(\S+)$/i);
    if (!match) return false;
    const provided = match[1];
    // Constant-time comparison via SHA-256 digests avoids leaking token length
    const providedDigest = crypto.createHash('sha256').update(provided, 'utf8').digest();
    const expectedDigest = crypto.createHash('sha256').update(expectedToken, 'utf8').digest();
    return crypto.timingSafeEqual(providedDigest, expectedDigest);
}

function createAuthMiddleware(getExpectedToken, listenPort) {
    return function bridgeAuthMiddleware(req, res, next) {
        const hostHeader = req.headers ? req.headers.host : '';
        if (!isAllowedLoopbackHost(hostHeader, listenPort)) {
            return res.status(403).json({ error: 'Forbidden: invalid Host header' });
        }
        const originHeader = req.headers ? req.headers.origin : undefined;
        if (!isAllowedLoopbackOrigin(originHeader)) {
            return res.status(403).json({ error: 'Forbidden: cross-origin requests are not allowed' });
        }
        const expected = typeof getExpectedToken === 'function' ? getExpectedToken() : getExpectedToken;
        if (!expected) {
            return res.status(503).json({ error: 'Bridge authentication token not configured' });
        }
        const authHeader = req.headers ? req.headers.authorization : '';
        if (!verifyBearerToken(authHeader, expected)) {
            return res.status(401).json({ error: 'Unauthorized' });
        }
        return next();
    };
}

function canUseChromiumSandbox() {
    if (process.platform !== 'linux') return true;
    if (process.env.FLATPAK_ID) return false;
    if (typeof process.getuid === 'function' && process.getuid() === 0) return false;
    try {
        if (fs.existsSync('/proc/sys/kernel/unprivileged_userns_clone')) {
            const val = fs.readFileSync('/proc/sys/kernel/unprivileged_userns_clone', 'utf8').trim();
            if (val === '0') return false;
        }
    } catch (e) {}
    try {
        if (fs.existsSync('/proc/sys/kernel/apparmor_restrict_unprivileged_userns')) {
            const val = fs.readFileSync('/proc/sys/kernel/apparmor_restrict_unprivileged_userns', 'utf8').trim();
            if (val === '1') return false;
        }
    } catch (e) {}
    return true;
}

app.use(createAuthMiddleware(() => bridgeAuthToken, port));
app.use(express.json({ limit: '50mb' }));

const dataDir = process.env.WHATSAPP_DATA_DIR || __dirname;
const configuredAgentName = (process.env.WHATSAPP_AGENT_NAME || '').trim();
const sessionDir = path.join(dataDir, '.wpp_session');
const uploadDir = path.join(dataDir, 'uploads');
const customWaJsPath = path.join(dataDir, 'wppconnect-wa.js');

if (require.main === module) {
    if (!fs.existsSync(uploadDir)) {
        fs.mkdirSync(uploadDir, { recursive: true });
    }
    if (!fs.existsSync(sessionDir)) {
        fs.mkdirSync(sessionDir, { recursive: true });
    }
}

const upload = multer({ dest: uploadDir });

let browser = null;
let page = null;
let isReady = false;
let currentQR = null;
let isShuttingDown = false;
let isInitializing = false;
let lastInitError = null;
let checkInterval = null;
let retryTimeout = null;
let server = null;

if (require.main === module) {
    process.on('uncaughtException', (err) => {
        const errStr = err ? err.toString() : '';
        if (isShuttingDown) {
            console.log('Ignored uncaught error during shutdown:', err.message);
        } else if (errStr.includes('Execution context was destroyed') || errStr.includes('Target closed') || errStr.includes('Session closed')) {
            console.log('Ignored benign Puppeteer exception:', errStr);
        } else {
            console.error('Uncaught Exception:', err);
            process.exit(1);
        }
    });

    process.on('unhandledRejection', (reason, promise) => {
        const reasonStr = reason ? reason.toString() : '';
        if (isShuttingDown) {
            console.log('Ignored unhandled rejection during shutdown');
        } else if (reasonStr.includes('Execution context was destroyed') || reasonStr.includes('Target closed') || reasonStr.includes('Session closed')) {
            console.log('Ignored benign Puppeteer rejection:', reasonStr);
        } else {
            console.error('Unhandled Rejection at:', promise, 'reason:', reason);
        }
    });
}

function getWaJsSource() {
    if (fs.existsSync(customWaJsPath)) {
        try {
            const rawBytes = fs.readFileSync(customWaJsPath);
            if (expectedWaJsSha256) {
                const actualHash = crypto.createHash('sha256').update(rawBytes).digest('hex').toLowerCase();
                if (actualHash !== expectedWaJsSha256) {
                    console.error(
                        `Refusing custom WA-JS at ${customWaJsPath}: SHA-256 mismatch ` +
                        `(expected ${expectedWaJsSha256}, got ${actualHash}). Falling back to bundled WA-JS.`
                    );
                } else {
                    console.log(`Using verified custom WA-JS from ${customWaJsPath}`);
                    return rawBytes.toString('utf8');
                }
            } else {
                console.log(`Using custom hot-patched WA-JS from ${customWaJsPath}`);
                return rawBytes.toString('utf8');
            }
        } catch (e) {
            console.error(`Failed to read custom WA-JS at ${customWaJsPath}, falling back to bundled:`, e);
        }
    }

    try {
        const pkgPath = require.resolve('@wppconnect/wa-js/package.json');
        const distFile = path.join(path.dirname(pkgPath), 'dist', 'wppconnect-wa.js');
        if (fs.existsSync(distFile)) {
            return fs.readFileSync(distFile, 'utf8');
        }
    } catch (e) {}

    try {
        const mainPath = require.resolve('@wppconnect/wa-js');
        const distFile = path.join(path.dirname(mainPath), 'wppconnect-wa.js');
        if (fs.existsSync(distFile)) {
            return fs.readFileSync(distFile, 'utf8');
        }
    } catch (e) {}

    const localFallback = path.join(__dirname, 'node_modules', '@wppconnect', 'wa-js', 'dist', 'wppconnect-wa.js');
    if (fs.existsSync(localFallback)) {
        return fs.readFileSync(localFallback, 'utf8');
    }

    throw new Error('Could not locate wppconnect-wa.js distribution bundle.');
}

async function injectWaJs() {
    if (!page) return false;
    try {
        const waJsCode = getWaJsSource();
        await page.evaluate(waJsCode);
        await page.waitForFunction(() => typeof window.WPP !== 'undefined' && window.WPP.isReady, { timeout: 15000 });
        console.log('WA-JS successfully injected and ready.');
        return true;
    } catch (e) {
        console.error('WA-JS injection waiting/failed:', e.message);
        return false;
    }
}

function ensureExecutablePermissions(targetDir) {
    if (!targetDir || !fs.existsSync(targetDir)) return;
    const helperNames = new Set([
        'chrome',
        'chrome_crashpad_handler',
        'crashpad_handler',
        'chrome_sandbox',
        'chrome-wrapper',
        'chromedriver',
        'chrome_management_service',
        'interactive_ui_tests',
        'xdg-mime',
        'xdg-settings'
    ]);

    const fixDir = (dir, depth = 0) => {
        if (depth > 5) return;
        try {
            const entries = fs.readdirSync(dir, { withFileTypes: true });
            for (const entry of entries) {
                if (entry.name.startsWith('.chrome-staging')) continue;
                const full = path.join(dir, entry.name);
                if (entry.isDirectory()) {
                    fixDir(full, depth + 1);
                } else if (entry.isFile()) {
                    const isHelper = (
                        helperNames.has(entry.name) ||
                        entry.name.startsWith('chrome') ||
                        entry.name.toLowerCase().includes('crashpad') ||
                        entry.name.endsWith('.so') ||
                        entry.name.includes('.so.')
                    );
                    if (isHelper) {
                        try {
                            fs.chmodSync(full, 0o755);
                        } catch (e) {}
                    }
                }
            }
        } catch (e) {}
    };

    fixDir(targetDir);
}

function findChromeExecutable() {
    for (const explicitEnv of [process.env.CHROME_EXECUTABLE_PATH, process.env.PUPPETEER_EXECUTABLE_PATH]) {
        if (explicitEnv && fs.existsSync(explicitEnv)) {
            try {
                ensureExecutablePermissions(path.dirname(explicitEnv));
                fs.accessSync(explicitEnv, fs.constants.X_OK);
                return explicitEnv;
            } catch (e) {}
        }
    }

    const candidateDirs = [
        process.env.PUPPETEER_CACHE_DIR,
        process.env.XDG_CACHE_HOME ? path.join(process.env.XDG_CACHE_HOME, 'puppeteer') : null,
        path.join(process.env.HOME || '', '.cache', 'puppeteer'),
        '/app/share/puppeteer',
        '/usr/bin',
        '/usr/local/bin'
    ].filter(Boolean);

    const searchDir = (current, bucket, depth = 0) => {
        if (depth > 6) return;
        try {
            const entries = fs.readdirSync(current, { withFileTypes: true });
            for (const entry of entries) {
                if (entry.name.startsWith('.chrome-staging')) continue;
                const full = path.join(current, entry.name);
                if (entry.isDirectory()) {
                    searchDir(full, bucket, depth + 1);
                } else if (entry.isFile() || entry.isSymbolicLink()) {
                    if (entry.name === 'chrome' || entry.name === 'chromium' || entry.name === 'google-chrome' || entry.name === 'google-chrome-stable') {
                        try {
                            try {
                                fs.chmodSync(full, 0o755);
                            } catch (e) {}
                            fs.accessSync(full, fs.constants.X_OK);
                            bucket.push(full);
                        } catch (e) {}
                    } else if (entry.name === 'chrome_crashpad_handler' || entry.name.toLowerCase().includes('crashpad') || entry.name === 'chrome_sandbox' || entry.name === 'chrome-wrapper') {
                        try {
                            fs.chmodSync(full, 0o755);
                        } catch (e) {}
                    }
                }
            }
        } catch (e) {}
    };

    for (const dir of candidateDirs) {
        if (!fs.existsSync(dir)) continue;
        const dirCandidates = [];
        searchDir(dir, dirCandidates);
        if (dirCandidates.length > 0) {
            dirCandidates.sort().reverse();
            const chosen = dirCandidates[0];
            ensureExecutablePermissions(path.dirname(chosen));
            return chosen;
        }
    }
    return null;
}

const browserMentionHelper = `
function normalizeJidInBrowser(raw) {
    if (!raw) return '';
    let s = '';
    if (typeof raw === 'string') {
        s = raw;
    } else if (typeof raw === 'object') {
        if (typeof raw._serialized === 'string' && raw._serialized) {
            s = raw._serialized;
        } else if (raw.user && raw.server) {
            s = String(raw.user) + '@' + String(raw.server);
        } else if (typeof raw.id === 'string' && raw.id) {
            s = raw.id.includes('@') ? raw.id : (raw.server ? (raw.id + '@' + String(raw.server)) : raw.id);
        } else if (typeof raw.toString === 'function') {
            const str = raw.toString();
            if (str && str !== '[object Object]') {
                s = str;
            }
        }
    }
    s = String(s || '').trim().toLowerCase();
    if (!s || s === '[object object]') return '';

    const atIdx = s.indexOf('@');
    if (atIdx !== -1) {
        let userPart = s.slice(0, atIdx).split(':')[0].replace(/^\\+/, '').trim();
        let serverPart = s.slice(atIdx + 1).trim();
        if (!userPart || !serverPart) return '';
        if (serverPart === 's.whatsapp.net') {
            serverPart = 'c.us';
        }
        return userPart + '@' + serverPart;
    }
    return s.split(':')[0].replace(/^\\+/, '').trim();
}

function extractJidUserInBrowser(raw) {
    const norm = normalizeJidInBrowser(raw);
    if (!norm) return '';
    const atIdx = norm.indexOf('@');
    return atIdx !== -1 ? norm.slice(0, atIdx) : norm;
}

function extractIterableInBrowser(val) {
    if (!val) return [];
    if (Array.isArray(val)) return val;
    try {
        if (typeof val.toArray === 'function') {
            const arr = val.toArray();
            if (Array.isArray(arr)) return arr;
        }
        if (Array.isArray(val.models)) return val.models;
        if (typeof val[Symbol.iterator] === 'function' && typeof val !== 'string') {
            return Array.from(val);
        }
    } catch (e) {}
    return [];
}

function escapeRegExpInBrowser(str) {
    return String(str).replace(/[.*+?^{}$()|[\\]\\\\]/g, '\\\\$&');
}

async function collectMyIdentifiersInBrowser(agentName) {
    const jids = new Set();
    const users = new Set();
    const handles = new Set();
    const rawWids = [];

    const addId = (raw) => {
        if (!raw) return;
        if (typeof raw === 'object') {
            rawWids.push(raw);
        }
        const norm = normalizeJidInBrowser(raw);
        if (!norm) return;
        jids.add(norm);
        const u = extractJidUserInBrowser(norm);
        if (u) users.add(u);
    };

    const addHandle = (raw) => {
        if (typeof raw !== 'string') return;
        const clean = raw.trim().replace(/^@+/, '').trim();
        if (clean.length >= 2) {
            handles.add(clean.toLowerCase());
        }
    };

    addHandle(agentName);

    const wpp = (typeof window !== 'undefined' && window.WPP) ? window.WPP : null;
    if (wpp && wpp.conn) {
        const connFns = ['getMyUserId', 'getMyUserWid', 'getMyUserLid', 'getMyDeviceId'];
        for (const fn of connFns) {
            try {
                if (typeof wpp.conn[fn] === 'function') {
                    addId(wpp.conn[fn]());
                }
            } catch (e) {}
        }
    }

    const userPrefs = wpp && wpp.whatsapp && wpp.whatsapp.UserPrefs;
    if (userPrefs) {
        const prefFns = [
            'getMaybeMeUser',
            'getMeUser',
            'getMaybeMePnUser',
            'getMePnUserOrThrow',
            'getMaybeMeLidUser',
            'getMeLidUserOrThrow',
            'getMeLidUser',
            'getMaybeMeLid',
            'getMe'
        ];
        for (const fn of prefFns) {
            try {
                if (typeof userPrefs[fn] === 'function') {
                    addId(userPrefs[fn]());
                }
            } catch (e) {}
        }
    }

    const connObj = wpp && wpp.whatsapp && wpp.whatsapp.Conn;
    if (connObj) {
        try { addId(connObj.wid); } catch (e) {}
        try { addId(connObj.me); } catch (e) {}
        try { addId(connObj.lid); } catch (e) {}
        try { addId(connObj.meLid); } catch (e) {}
        try { addHandle(connObj.pushname); } catch (e) {}
    }

    // Cross-resolve PN <-> LID so we always know both our @c.us and @lid even if a UserPrefs getter breaks
    const initialJids = Array.from(jids);
    const lidPnCache = wpp && wpp.whatsapp && wpp.whatsapp.lidPnCache;
    if (lidPnCache) {
        for (const wid of rawWids.slice()) {
            try {
                if (typeof lidPnCache.getCurrentLid === 'function') {
                    addId(lidPnCache.getCurrentLid(wid));
                }
            } catch (e) {}
            try {
                if (typeof lidPnCache.getPhoneNumber === 'function') {
                    addId(lidPnCache.getPhoneNumber(wid));
                }
            } catch (e) {}
        }
        for (const jid of initialJids) {
            try {
                if (jid.endsWith('@c.us') && typeof lidPnCache.getCurrentLid === 'function') {
                    addId(lidPnCache.getCurrentLid(jid));
                } else if (jid.endsWith('@lid') && typeof lidPnCache.getPhoneNumber === 'function') {
                    addId(lidPnCache.getPhoneNumber(jid));
                }
            } catch (e) {}
        }
    }

    if (wpp && wpp.contact && typeof wpp.contact.getPnLidEntry === 'function') {
        for (const jid of initialJids) {
            if (!jid.endsWith('@c.us') && !jid.endsWith('@lid')) continue;
            try {
                const entry = await wpp.contact.getPnLidEntry(jid);
                if (entry) {
                    addId(entry.lid);
                    addId(entry.phoneNumber);
                    if (entry.contact) {
                        addId(entry.contact.id);
                        addId(entry.contact.lid);
                        addId(entry.contact.phoneNumber);
                        addHandle(entry.contact.pushname);
                        addHandle(entry.contact.username);
                        addHandle(entry.contact.verifiedName);
                    }
                }
            } catch (e) {}
        }
    }

    if (wpp && wpp.profile && typeof wpp.profile.getMyProfileName === 'function') {
        try {
            const pName = await wpp.profile.getMyProfileName();
            addHandle(pName);
        } catch (e) {}
    }

    if (wpp && wpp.contact && typeof wpp.contact.get === 'function') {
        for (const jid of Array.from(jids)) {
            try {
                const c = await wpp.contact.get(jid);
                if (c) {
                    addHandle(c.pushname);
                    addHandle(c.username);
                    addHandle(c.verifiedName);
                    break;
                }
            } catch (e) {}
        }
    }

    return { jids, users, handles, rawWids };
}

async function jidMatchesMeInBrowser(rawJid, myInfo) {
    if (!rawJid || !myInfo) return false;
    const norm = normalizeJidInBrowser(rawJid);
    if (!norm) return false;
    if (myInfo.jids.has(norm)) return true;

    const userPart = extractJidUserInBrowser(norm);
    const isUserDomain = !norm.includes('@') || norm.endsWith('@c.us') || norm.endsWith('@lid');
    if (userPart && isUserDomain && myInfo.users.has(userPart)) {
        return true;
    }

    const wpp = (typeof window !== 'undefined' && window.WPP) ? window.WPP : null;
    if (norm.endsWith('@lid') || norm.endsWith('@c.us')) {
        const lidPnCache = wpp && wpp.whatsapp && wpp.whatsapp.lidPnCache;
        if (lidPnCache) {
            try {
                const alt = norm.endsWith('@lid')
                    ? (typeof lidPnCache.getPhoneNumber === 'function' ? lidPnCache.getPhoneNumber(rawJid) || lidPnCache.getPhoneNumber(norm) : null)
                    : (typeof lidPnCache.getCurrentLid === 'function' ? lidPnCache.getCurrentLid(rawJid) || lidPnCache.getCurrentLid(norm) : null);
                const altNorm = normalizeJidInBrowser(alt);
                if (altNorm && (myInfo.jids.has(altNorm) || myInfo.users.has(extractJidUserInBrowser(altNorm)))) {
                    return true;
                }
            } catch (e) {}
        }

        if (wpp && wpp.contact && typeof wpp.contact.getPnLidEntry === 'function') {
            try {
                const entry = await wpp.contact.getPnLidEntry(norm);
                if (entry) {
                    const resolvedCandidates = [
                        entry.phoneNumber,
                        entry.lid,
                        entry.contact && entry.contact.id,
                        entry.contact && entry.contact.lid,
                        entry.contact && entry.contact.phoneNumber
                    ];
                    for (const rc of resolvedCandidates) {
                        const rcNorm = normalizeJidInBrowser(rc);
                        if (rcNorm && (myInfo.jids.has(rcNorm) || myInfo.users.has(extractJidUserInBrowser(rcNorm)))) {
                            return true;
                        }
                    }
                }
            } catch (e) {}
        }
    }

    return false;
}

function extractMessageTextFieldInBrowser(msg, field) {
    if (!msg || typeof msg !== 'object') return '';
    const candidates = [
        msg[field],
        msg._data && msg._data[field],
        msg.attributes && msg.attributes[field]
    ];
    try {
        if (typeof msg.get === 'function') {
            candidates.push(msg.get(field));
        }
    } catch (e) {}
    for (const c of candidates) {
        if (typeof c === 'string' && c.trim().length > 0) {
            return c;
        }
    }
    return '';
}

async function detectMessageMentionInBrowser(msg, agentName) {
    if (!msg) return { mentioned: false, reason: '' };
    const myInfo = await collectMyIdentifiersInBrowser(agentName);

    // 1. Check all JID mention lists on the message
    const mentionCandidates = [];
    const listSources = [
        msg.mentionedJidList,
        msg.mentionedList,
        msg._data && msg._data.mentionedJidList,
        msg.attributes && msg.attributes.mentionedJidList
    ];
    try {
        if (typeof msg.get === 'function') {
            listSources.push(msg.get('mentionedJidList'));
        }
    } catch (e) {}
    for (const src of listSources) {
        for (const item of extractIterableInBrowser(src)) {
            if (item) mentionCandidates.push(item);
        }
    }
    try {
        if (typeof msg.mentionMap === 'function') {
            const mMap = msg.mentionMap();
            if (mMap && typeof mMap === 'object') {
                for (const k of Object.keys(mMap)) {
                    mentionCandidates.push(k);
                    if (mMap[k]) mentionCandidates.push(mMap[k]);
                }
            }
        }
    } catch (e) {}

    const seenMentionKeys = new Set();
    for (const cand of mentionCandidates) {
        const key = normalizeJidInBrowser(cand);
        if (!key || seenMentionKeys.has(key)) continue;
        seenMentionKeys.add(key);
        if (await jidMatchesMeInBrowser(cand, myInfo)) {
            return { mentioned: true, reason: 'jid' };
        }
    }

    // 2. Native MsgModel.isMentioned(wid) check
    if (typeof msg.isMentioned === 'function' && myInfo.rawWids.length > 0) {
        for (const wid of myInfo.rawWids) {
            try {
                if (msg.isMentioned(wid) === true) {
                    return { mentioned: true, reason: 'native_is_mentioned' };
                }
            } catch (e) {}
        }
    }

    // 3. Protocol group-wide mention (@everyone / @all)
    const nonJidMentions = (typeof msg.nonJidMentions === 'number')
        ? msg.nonJidMentions
        : ((msg._data && typeof msg._data.nonJidMentions === 'number')
            ? msg._data.nonJidMentions
            : (msg.attributes && typeof msg.attributes.nonJidMentions === 'number' ? msg.attributes.nonJidMentions : 0));
    if (typeof nonJidMentions === 'number' && (nonJidMentions & 1) !== 0) {
        return { mentioned: true, reason: 'mention_all' };
    }

    // 4. Quoted reply to one of our own messages (handles LID/PN mismatch and DM replies without quotedParticipant)
    const quotedObjs = [msg.quotedMsg, msg._quotedMsgObj].filter(Boolean);
    for (const qObj of quotedObjs) {
        if (qObj.fromMe || qObj.isSentByMe || (qObj.id && qObj.id.fromMe)) {
            return { mentioned: true, reason: 'quoted_from_me' };
        }
    }
    if ((msg.quotedMsgId && msg.quotedMsgId.fromMe) || (msg.quotedMsgKey && msg.quotedMsgKey.fromMe)) {
        return { mentioned: true, reason: 'quoted_from_me' };
    }

    const quotedJids = [
        msg.quotedParticipant,
        msg._data && msg._data.quotedParticipant,
        msg.attributes && msg.attributes.quotedParticipant,
        msg.quotedMsgId && msg.quotedMsgId.participant,
        msg.quotedMsgKey && msg.quotedMsgKey.participant
    ];
    for (const qObj of quotedObjs) {
        quotedJids.push(qObj.author, qObj.from);
    }
    const seenQuotedKeys = new Set();
    for (const qj of quotedJids) {
        const key = normalizeJidInBrowser(qj);
        if (!key || seenQuotedKeys.has(key)) continue;
        seenQuotedKeys.add(key);
        if (await jidMatchesMeInBrowser(qj, myInfo)) {
            return { mentioned: true, reason: 'quoted_participant' };
        }
    }

    // Fallback: look up quotedStanzaID in chat/MsgStore when WA-JS failed to hydrate _quotedMsgObj (e.g. LID reply)
    const quotedStanzaId = msg.quotedStanzaID || (msg._data && msg._data.quotedStanzaID) || (msg.attributes && msg.attributes.quotedStanzaID) || '';
    if (quotedStanzaId) {
        const msgChatNorm = normalizeJidInBrowser(msg.chatId || msg.from || (msg.id && msg.id.remote));
        const checkMsgModels = (models) => {
            for (const qm of models) {
                if (!qm || !qm.id) continue;
                const qStanza = (typeof qm.id === 'object' && qm.id.id) ? String(qm.id.id) : '';
                if (qStanza !== String(quotedStanzaId)) continue;
                const qRemoteNorm = normalizeJidInBrowser(qm.chatId || (qm.id && qm.id.remote) || qm.from);
                if (msgChatNorm && qRemoteNorm && qRemoteNorm !== msgChatNorm) continue;
                if (qm.fromMe || qm.isSentByMe || (qm.id && qm.id.fromMe)) {
                    return true;
                }
            }
            return false;
        };
        try {
            const chatMsgs = msg.chat && msg.chat.msgs;
            const chatModels = chatMsgs && (typeof chatMsgs.getModelsArray === 'function' ? chatMsgs.getModelsArray() : extractIterableInBrowser(chatMsgs));
            if (Array.isArray(chatModels) && checkMsgModels(chatModels)) {
                return { mentioned: true, reason: 'quoted_stanza' };
            }
        } catch (e) {}
        try {
            const wpp = (typeof window !== 'undefined' && window.WPP) ? window.WPP : null;
            const msgStore = wpp && wpp.whatsapp && wpp.whatsapp.MsgStore;
            const storeModels = msgStore && (typeof msgStore.getModelsArray === 'function' ? msgStore.getModelsArray() : extractIterableInBrowser(msgStore));
            if (Array.isArray(storeModels) && checkMsgModels(storeModels)) {
                return { mentioned: true, reason: 'quoted_stanza' };
            }
        } catch (e) {}
    }

    // 5. Fallback text/caption scan for @<myPhone>, @<myLid>, or @<pushname/username/agentName>
    const rawType = typeof msg.type === 'string' ? msg.type.trim().toLowerCase() : '';
    const isMediaMsg = Boolean(msg.isMedia || msg.hasMedia) || ['image', 'video', 'document', 'sticker', 'ptt', 'audio', 'ptv'].includes(rawType);
    const textParts = [];
    if (!isMediaMsg && typeof msg.body === 'string' && msg.body.trim()) {
        textParts.push(msg.body);
    }
    const extractedCaption = extractMessageTextFieldInBrowser(msg, 'caption');
    if (extractedCaption) {
        textParts.push(extractedCaption);
    }
    const extractedComment = extractMessageTextFieldInBrowser(msg, 'comment');
    if (extractedComment) {
        textParts.push(extractedComment);
    }
    const combinedText = textParts.join('\\n');

    if (combinedText) {
        const numRegex = new RegExp('(?:^|[^A-Za-z0-9._%+/-])@(\\\\d{6,20})(?=$|[^\\\\d])', 'g');
        let match;
        const checkedNums = new Set();
        while ((match = numRegex.exec(combinedText)) !== null) {
            const digits = match[1];
            if (!digits || checkedNums.has(digits)) continue;
            checkedNums.add(digits);
            if (myInfo.users.has(digits)) {
                return { mentioned: true, reason: 'text_id' };
            }
            if (await jidMatchesMeInBrowser(digits + '@lid', myInfo) || await jidMatchesMeInBrowser(digits + '@c.us', myInfo)) {
                return { mentioned: true, reason: 'text_id_resolved' };
            }
        }

        for (const handle of myInfo.handles) {
            const escaped = escapeRegExpInBrowser(handle);
            const handleRegex = new RegExp('(?:^|[^A-Za-z0-9._%+/-])@' + escaped + '(?=$|[^A-Za-z0-9_])', 'i');
            if (handleRegex.test(combinedText)) {
                return { mentioned: true, reason: 'text_handle' };
            }
        }
    }

    return { mentioned: false, reason: '' };
}
`;

const browserMessageVisibilityHelper = `
var NON_MESSAGE_TYPES = new Set([
    'gp2',
    'group_notification',
    'notification',
    'notification_template',
    'broadcast_notification',
    'e2e_notification',
    'protocol',
    'revoked',
    'call_log',
    'ciphertext',
    'reaction',
    'reaction_enc',
    'poll_update',
    'pinned_message',
    'pin_message',
    'keep_in_chat',
    'enc_comment',
    'event_response',
    'newsletter_notification',
    'newsletter_admin_invite',
    'biz_content_placeholder',
    'request_phone_number',
    'oversized',
    'unknown',
    'futureproof'
]);

var REVOKE_SUBTYPES = new Set(['revoke', 'sender_revoke', 'admin_revoke']);

function extractStanzaIdInBrowser(rawId) {
    if (!rawId) return '';
    if (typeof rawId === 'object' && rawId.id) {
        return String(rawId.id);
    }
    const serialized = typeof rawId === 'string' ? rawId : (rawId._serialized || '');
    if (serialized) {
        const parts = serialized.split('_');
        if (parts.length >= 3 && (parts[0] === 'true' || parts[0] === 'false')) {
            return parts[2];
        }
    }
    return '';
}

function isVisibleUserMessageInBrowser(msg, options) {
    if (!msg) return false;
    const allowFromMe = Boolean(options && options.allowFromMe);
    if (!allowFromMe && (msg.fromMe || msg.isSentByMe || (msg.id && msg.id.fromMe))) {
        return false;
    }

    const chatIdStr =
        (msg.chatId && (msg.chatId._serialized || msg.chatId)) ||
        (msg.from && (msg.from._serialized || msg.from)) ||
        (msg.id && msg.id.remote && (msg.id.remote._serialized || msg.id.remote)) ||
        '';
    if (
        msg.isStatusV3 ||
        msg.isBroadcast ||
        String(chatIdStr).includes('@broadcast') ||
        String(chatIdStr).endsWith('@newsletter')
    ) {
        return false;
    }

    if (
        msg.isNotification ||
        msg.isBizNotification ||
        msg.isPSA ||
        msg.invis ||
        msg.isMdHistoryMsg ||
        msg.asRevoked ||
        msg.isRevoked
    ) {
        return false;
    }

    const rawType = typeof msg.type === 'string' ? msg.type.trim().toLowerCase() : '';
    if (!rawType || NON_MESSAGE_TYPES.has(rawType)) {
        return false;
    }

    try {
        const sysTypes = window.WPP && window.WPP.whatsapp && window.WPP.whatsapp.enums && window.WPP.whatsapp.enums.SYSTEM_MESSAGE_TYPES;
        if (Array.isArray(sysTypes) && sysTypes.includes(rawType)) {
            return false;
        }
    } catch (e) {}

    const rawSubtype = typeof msg.subtype === 'string' ? msg.subtype.trim().toLowerCase() : '';
    if (rawSubtype && REVOKE_SUBTYPES.has(rawSubtype)) {
        return false;
    }

    if (msg.isUnreadType === false) {
        return false;
    }

    if (rawType === 'chat') {
        let getterCaption = '';
        try {
            if (typeof msg.get === 'function') {
                const gc = msg.get('caption');
                if (typeof gc === 'string') getterCaption = gc;
            }
        } catch (e) {}
        const hasText = [
            msg.body,
            msg.caption,
            msg._data && msg._data.caption,
            msg.attributes && msg.attributes.caption,
            getterCaption,
            msg.matchedText,
            msg.title
        ].some(
            v => typeof v === 'string' && v.trim().length > 0
        );
        const hasPayload = Boolean(
            msg.hasMedia ||
            msg.isMedia ||
            (typeof msg.lat === 'number' && typeof msg.lng === 'number') ||
            (msg.pollName && Array.isArray(msg.pollOptions) && msg.pollOptions.length > 0) ||
            (Array.isArray(msg.vcardList) && msg.vcardList.length > 0) ||
            msg.vcardFormattedName
        );
        if (!hasText && !hasPayload) {
            return false;
        }
    }

    return true;
}

function _getTrackedUnreadStoreInBrowser() {
    if (typeof window === 'undefined' || !window) return null;
    if (!window.__openAmityUnreadSeen || typeof window.__openAmityUnreadSeen !== 'object') {
        window.__openAmityUnreadSeen = {};
    }
    return window.__openAmityUnreadSeen;
}

function recordTrackedVisibleUnreadInBrowser(chatIds, msgId, stanzaId) {
    const store = _getTrackedUnreadStoreInBrowser();
    if (!store) return;
    const keys = [msgId, stanzaId].filter(Boolean).map(String);
    if (keys.length === 0) return;
    const cids = (Array.isArray(chatIds) ? chatIds : [chatIds]).filter(Boolean).map(String);
    for (const cid of cids) {
        if (!(store[cid] instanceof Set)) {
            store[cid] = new Set();
        }
        const set = store[cid];
        for (const k of keys) {
            set.add(k);
        }
        while (set.size > 200) {
            const oldest = set.values().next().value;
            set.delete(oldest);
        }
    }
}

function removeTrackedVisibleUnreadInBrowser(msgId, stanzaId) {
    const store = _getTrackedUnreadStoreInBrowser();
    if (!store) return;
    const keys = [msgId, stanzaId].filter(Boolean).map(String);
    if (keys.length === 0) return;
    for (const cid of Object.keys(store)) {
        const set = store[cid];
        if (!(set instanceof Set)) continue;
        for (const k of keys) {
            set.delete(k);
        }
        if (set.size === 0) {
            delete store[cid];
        }
    }
}

function clearTrackedVisibleUnreadForChatInBrowser(chatId) {
    const store = _getTrackedUnreadStoreInBrowser();
    if (!store || !chatId) return;
    delete store[String(chatId)];
}

async function getVisibleUnreadMessagesInBrowser(trackedOverride) {
    const unreadChats = await window.WPP.chat.list({ onlyWithUnreadMessage: true });
    const safeUnreadChats = Array.isArray(unreadChats) ? unreadChats : [];
    const activeUnreadChatIds = new Set();
    for (const chat of safeUnreadChats) {
        if (!chat || !chat.id) continue;
        if (typeof chat.unreadCount === 'number' && chat.unreadCount === 0) continue;
        const cid = String(chat.id._serialized || chat.id || '');
        if (cid) activeUnreadChatIds.add(cid);
    }

    const store = _getTrackedUnreadStoreInBrowser();
    if (store) {
        for (const cid of Object.keys(store)) {
            if (!activeUnreadChatIds.has(cid)) {
                delete store[cid];
            }
        }
    }

    const overrideSet = trackedOverride instanceof Set
        ? trackedOverride
        : (Array.isArray(trackedOverride) ? new Set(trackedOverride.filter(Boolean).map(String)) : null);

    const visibleItems = [];
    for (const chat of safeUnreadChats) {
        if (!chat || !chat.id) continue;
        const chatIdStr = String(chat.id._serialized || chat.id || '');
        if (chatIdStr.includes('@broadcast') || chatIdStr.endsWith('@newsletter')) {
            continue;
        }
        if (typeof chat.unreadCount === 'number' && chat.unreadCount === 0) {
            continue;
        }
        const count = (typeof chat.unreadCount === 'number' && chat.unreadCount > 0) ? chat.unreadCount : (chat.unreadCount < 0 ? 2 : 1);
        let msgs = [];
        try {
            msgs = await window.WPP.chat.getMessages(chat.id, { count: count, onlyUnread: true });
        } catch (e) {
            msgs = [];
        }
        if (!Array.isArray(msgs)) continue;

        const chatVisible = [];
        const seenKeys = new Set();
        for (const msg of msgs) {
            if (isVisibleUserMessageInBrowser(msg)) {
                const mId = (msg.id && (msg.id._serialized || (typeof msg.id === 'string' ? msg.id : ''))) || '';
                const mStanza = extractStanzaIdInBrowser(msg.id);
                const k = mStanza || mId;
                if (k) seenKeys.add(k);
                chatVisible.push({ msg, chat });
            }
        }

        // Parity with countVisibleUnreadInBrowser: when a subsequent revoked/system event
        // displaces a tracked live unread message out of getMessages({ onlyUnread: true }),
        // recover tracked visible unread messages from the recent tail without returning old read messages.
        if (chatVisible.length < count && msgs.length > chatVisible.length) {
            const trackedSet = overrideSet || (store && store[chatIdStr] instanceof Set ? store[chatIdStr] : null);
            if (trackedSet && trackedSet.size > 0) {
                const tailCount = Math.min(Math.max(count + 20, 30), 200);
                let tailMsgs = [];
                try {
                    tailMsgs = await window.WPP.chat.getMessages(chat.id, { count: tailCount });
                } catch (e) {
                    tailMsgs = [];
                }
                if (Array.isArray(tailMsgs) && tailMsgs.length > 0) {
                    const recovered = [];
                    let visibleIncomingSeen = 0;
                    for (let i = tailMsgs.length - 1; i >= 0; i--) {
                        const m = tailMsgs[i];
                        if (!isVisibleUserMessageInBrowser(m)) continue;
                        if (visibleIncomingSeen >= count) break;
                        visibleIncomingSeen++;
                        const mId = (m.id && (m.id._serialized || (typeof m.id === 'string' ? m.id : ''))) || '';
                        const mStanza = extractStanzaIdInBrowser(m.id);
                        const k = mStanza || mId;
                        if (k && seenKeys.has(k)) continue;
                        if ((mId && trackedSet.has(mId)) || (mStanza && trackedSet.has(mStanza))) {
                            if (k) seenKeys.add(k);
                            recovered.push({ msg: m, chat });
                        }
                    }
                    recovered.reverse();
                    chatVisible.unshift(...recovered);
                }
            }
        }

        for (const item of chatVisible) {
            visibleItems.push(item);
        }
    }
    return visibleItems;
}

async function countVisibleUnreadInBrowser(filters) {
    const safeFilters = (filters && typeof filters === 'object') ? filters : {};
    const unreadChats = await window.WPP.chat.list({ onlyWithUnreadMessage: true });
    const filteredUnreadChats = [];
    const visibleItems = [];

    for (const chat of (Array.isArray(unreadChats) ? unreadChats : [])) {
        if (!chat || !chat.id) continue;
        const chatIdStr = String(chat.id._serialized || chat.id || '');
        if (chatIdStr.includes('@broadcast') || chatIdStr.endsWith('@newsletter')) {
            continue;
        }
        if (typeof chat.unreadCount === 'number' && chat.unreadCount === 0) {
            continue;
        }
        filteredUnreadChats.push(chat);
        const count = (typeof chat.unreadCount === 'number' && chat.unreadCount > 0) ? chat.unreadCount : (chat.unreadCount < 0 ? 2 : 1);
        let msgs = [];
        try {
            msgs = await window.WPP.chat.getMessages(chat.id, { count: count, onlyUnread: true });
        } catch (e) {
            msgs = [];
        }
        if (!Array.isArray(msgs)) continue;
        for (const msg of msgs) {
            if (isVisibleUserMessageInBrowser(msg)) {
                visibleItems.push({ msg, chat });
            }
        }
    }

    const totalVisibleCount = visibleItems.length;
    const chatIdSet = new Set(Array.isArray(safeFilters.chatIds) ? safeFilters.chatIds.filter(Boolean).map(String) : []);
    const msgIdSet = new Set(Array.isArray(safeFilters.msgIds) ? safeFilters.msgIds.filter(Boolean).map(String) : []);
    const stanzaIdSet = new Set(Array.isArray(safeFilters.stanzaIds) ? safeFilters.stanzaIds.filter(Boolean).map(String) : []);
    const hasUntrackedFlag = Boolean(safeFilters.hasUntracked);

    const matchedMsgKeys = new Set();
    let matchedChatCount = 0;

    for (const item of visibleItems) {
        const msg = item.msg;
        const chat = item.chat;
        const msgId = (msg.id && (msg.id._serialized || (typeof msg.id === 'string' ? msg.id : ''))) || '';
        const stanzaId = extractStanzaIdInBrowser(msg.id);
        const chatIdCandidates = [
            chat && chat.id && (chat.id._serialized || chat.id),
            msg && msg.chatId && (msg.chatId._serialized || msg.chatId),
            msg && msg.from && (msg.from._serialized || msg.from)
        ].filter(Boolean).map(String);

        if ((msgId && msgIdSet.has(msgId)) || (stanzaId && stanzaIdSet.has(stanzaId))) {
            matchedMsgKeys.add(stanzaId || msgId);
        }
        if (chatIdCandidates.some(cid => chatIdSet.has(cid))) {
            matchedChatCount++;
        }
    }

    // Fallback tail scan on confirmed-unread chats when tracked message IDs were pushed out
    // of getMessages({ onlyUnread: true }) by a subsequent revoked/system/protocol event.
    if (!hasUntrackedFlag && (msgIdSet.size > 0 || stanzaIdSet.size > 0) && matchedMsgKeys.size === 0) {
        for (const chat of filteredUnreadChats) {
            const unreadTarget = (typeof chat.unreadCount === 'number' && chat.unreadCount > 0)
                ? chat.unreadCount
                : (chat.unreadCount < 0 ? 2 : 1);
            const tailCount = Math.min(Math.max(unreadTarget + 20, 30), 200);
            let tailMsgs = [];
            try {
                tailMsgs = await window.WPP.chat.getMessages(chat.id, { count: tailCount });
            } catch (e) {
                tailMsgs = [];
            }
            if (!Array.isArray(tailMsgs) || tailMsgs.length === 0) continue;

            let visibleIncomingSeen = 0;
            for (let i = tailMsgs.length - 1; i >= 0; i--) {
                const m = tailMsgs[i];
                if (!isVisibleUserMessageInBrowser(m)) {
                    continue;
                }
                if (visibleIncomingSeen >= unreadTarget) {
                    break;
                }
                const mId = (m.id && (m.id._serialized || (typeof m.id === 'string' ? m.id : ''))) || '';
                const mStanza = extractStanzaIdInBrowser(m.id);
                if ((mId && msgIdSet.has(mId)) || (mStanza && stanzaIdSet.has(mStanza))) {
                    matchedMsgKeys.add(mStanza || mId);
                }
                visibleIncomingSeen++;
            }
        }
    }

    const matchedMsgCount = matchedMsgKeys.size;
    let visibleCount = totalVisibleCount;
    if (!hasUntrackedFlag && (msgIdSet.size > 0 || stanzaIdSet.size > 0)) {
        visibleCount = matchedMsgCount;
    } else if (chatIdSet.size > 0) {
        visibleCount = matchedChatCount;
    }

    return {
        visibleCount,
        totalVisibleCount,
        matchedMsgCount,
        matchedChatCount
    };
}
`;

async function ensureListenersAttached() {
    if (!page) return false;
    try {
        return await page.evaluate(async (visibilityHelper, mentionHelper, agentName) => {
            eval(visibilityHelper);
            eval(mentionHelper);
            if (typeof window.WPP === 'undefined' || !window.WPP.isReady) {
                return false;
            }

            if (!window.__wpp_listeners_attached) {
                window.__wpp_listeners_attached = true;

                window.WPP.on('conn.auth_code_change', (authCode) => {
                    if (authCode && authCode.fullCode) {
                        window.nodeOnQrCode(authCode.fullCode);
                    }
                });

                window.WPP.on('conn.authenticated', () => {
                    window.nodeOnAuthenticated();
                    window.nodeOnReady();
                });

                window.WPP.on('conn.main_ready', async () => {
                    try {
                        if (await window.WPP.conn.isAuthenticated()) {
                            window.nodeOnReady();
                        }
                    } catch (e) {}
                });

                window.WPP.on('chat.new_message', async (msg) => {
                    try {
                        if (!isVisibleUserMessageInBrowser(msg)) {
                            return;
                        }

                        // Determine chat identifiers
                        const widStr = (w) => {
                            if (!w) return '';
                            if (typeof w === 'string') return w;
                            if (typeof w._serialized === 'string' && w._serialized) return w._serialized;
                            if (w.user && w.server) return `${w.user}@${w.server}`;
                            if (typeof w.toString === 'function') {
                                const s = w.toString();
                                if (s && s !== '[object Object]') return s;
                            }
                            return '';
                        };
                        const rawFrom = widStr(msg.from);
                        const rawChatId = widStr(msg.chatId) || rawFrom;
                        const rawAuthor = widStr(msg.author) || rawFrom;
                        const isGroup = Boolean(msg.isGroupMsg || rawChatId.endsWith('@g.us'));

                        const targetId = isGroup ? rawAuthor : rawFrom;
                        let resolvedSenderId = targetId;
                        let senderName = msg.notifyName || '';

                        // 4. Resolve LID / Contact / Phone number
                        if (targetId) {
                            // Try getPnLidEntry
                            try {
                                const entry = await window.WPP.contact.getPnLidEntry(targetId);
                                if (entry) {
                                    if (entry.phoneNumber) {
                                        resolvedSenderId = entry.phoneNumber._serialized || (entry.phoneNumber.id ? entry.phoneNumber.id + '@c.us' : resolvedSenderId);
                                    }
                                    if (entry.contact) {
                                        senderName = senderName || entry.contact.name || entry.contact.pushname || entry.contact.shortName || '';
                                    }
                                }
                            } catch (e) {}

                            // Try contact.get
                            if (!senderName || resolvedSenderId.includes('@lid')) {
                                try {
                                    const contact = await window.WPP.contact.get(targetId) || (resolvedSenderId !== targetId ? await window.WPP.contact.get(resolvedSenderId) : null);
                                    if (contact) {
                                        senderName = senderName || contact.name || contact.pushname || contact.shortName || contact.formattedName || '';
                                        if (resolvedSenderId.includes('@lid')) {
                                            const cid = (contact.id && (contact.id._serialized || contact.id)) || '';
                                            if (cid.includes('@c.us')) {
                                                resolvedSenderId = cid;
                                            } else if (contact.phoneNumber) {
                                                const pn = contact.phoneNumber._serialized || (contact.phoneNumber.id ? contact.phoneNumber.id + '@c.us' : (typeof contact.phoneNumber === 'string' ? contact.phoneNumber : ''));
                                                if (pn) resolvedSenderId = pn.includes('@') ? pn : pn + '@c.us';
                                            }
                                        }
                                    }
                                } catch (e) {}
                            }

                            // Try contact list matching
                            if (!senderName || resolvedSenderId.includes('@lid')) {
                                try {
                                    const contacts = await window.WPP.contact.list();
                                    const matched = contacts.find(c => {
                                        const cid = (c.id && (c.id._serialized || c.id)) || '';
                                        const clid = (c.lid && (c.lid._serialized || c.lid)) || '';
                                        return cid === targetId || clid === targetId || (resolvedSenderId && (cid === resolvedSenderId || clid === resolvedSenderId));
                                    });
                                    if (matched) {
                                        senderName = senderName || matched.name || matched.pushname || matched.shortName || '';
                                        const cid = (matched.id && (matched.id._serialized || matched.id)) || '';
                                        if (cid.includes('@c.us')) {
                                            resolvedSenderId = cid;
                                        }
                                    }
                                } catch (e) {}
                            }

                            // If DM, try chat.get for chat name
                            if (!isGroup) {
                                try {
                                    const chat = await window.WPP.chat.get(rawChatId);
                                    if (chat) {
                                        senderName = senderName || chat.name || chat.formattedTitle || '';
                                    }
                                } catch (e) {}
                            }
                        }

                        // Group name (groups only)
                        let groupName = '';
                        if (isGroup) {
                            try {
                                const chat = await window.WPP.chat.get(rawChatId);
                                groupName = (chat && (chat.name || chat.formattedTitle)) || '';
                            } catch (e) {}
                        }

                        // Mention / reply-to-me detection
                        let mentioned = false;
                        let mentionReason = '';
                        try {
                            const mentionRes = await detectMessageMentionInBrowser(msg, agentName);
                            if (mentionRes) {
                                mentioned = Boolean(mentionRes.mentioned);
                                mentionReason = String(mentionRes.reason || '');
                            }
                        } catch (e) {}

                        const finalChatId = isGroup ? rawChatId : resolvedSenderId;
                        const msgId = (msg.id && (msg.id._serialized || (typeof msg.id === 'string' ? msg.id : ''))) || '';
                        const msgStanzaId = extractStanzaIdInBrowser(msg.id);
                        const msgType = typeof msg.type === 'string' ? msg.type.trim().toLowerCase() : 'chat';
                        const subtype = typeof msg.subtype === 'string' ? msg.subtype.trim().toLowerCase() : '';
                        recordTrackedVisibleUnreadInBrowser([rawChatId, finalChatId], msgId, msgStanzaId);
                        const payload = JSON.stringify({
                            chatId: finalChatId,
                            rawChatId: rawChatId || '',
                            senderName: senderName || '',
                            isGroup: Boolean(isGroup),
                            groupName: groupName || '',
                            mentioned: Boolean(mentioned),
                            mentionReason: mentionReason,
                            msgId: msgId,
                            msgStanzaId: msgStanzaId,
                            msgType: msgType,
                            subtype: subtype
                        });
                        window.nodeOnMsgReceived(payload);
                    } catch (e) {
                        console.error('Error handling incoming message event:', e);
                    }
                });

                const emitRevokedMsg = (msgId, msgStanzaId, chatId, revokeType) => {
                    if (!msgId && !msgStanzaId) return;
                    removeTrackedVisibleUnreadInBrowser(msgId, msgStanzaId);
                    try {
                        if (typeof window.nodeOnMsgRevoked === 'function') {
                            window.nodeOnMsgRevoked(JSON.stringify({
                                msgId: msgId || '',
                                msgStanzaId: msgStanzaId || '',
                                chatId: chatId || '',
                                revokeType: revokeType || 'revoke'
                            }));
                        }
                    } catch (e) {}
                };

                window.WPP.on('chat.msg_revoke', (evt) => {
                    try {
                        if (!evt) return;
                        const refIdObj = evt.refId;
                        const refId = (refIdObj && (refIdObj._serialized || (typeof refIdObj === 'string' ? refIdObj : ''))) || '';
                        const refStanzaId = extractStanzaIdInBrowser(refIdObj);
                        const chatId =
                            (refIdObj && refIdObj.remote && (refIdObj.remote._serialized || refIdObj.remote)) ||
                            (evt.from && (evt.from._serialized || evt.from)) ||
                            (evt.to && (evt.to._serialized || evt.to)) ||
                            '';
                        emitRevokedMsg(refId, refStanzaId, chatId, evt.type || 'revoke');
                    } catch (e) {
                        console.error('Error handling message revoke event:', e);
                    }
                });

                try {
                    const msgStore = window.WPP.whatsapp && window.WPP.whatsapp.MsgStore;
                    if (msgStore && typeof msgStore.on === 'function') {
                        msgStore.on('change:type', (msg) => {
                            try {
                                if (!msg || msg.fromMe || msg.isSentByMe || (msg.id && msg.id.fromMe)) return;
                                if (msg.type === 'revoked' || msg.asRevoked || msg.isRevoked) {
                                    const msgId = (msg.id && (msg.id._serialized || (typeof msg.id === 'string' ? msg.id : ''))) || '';
                                    const msgStanzaId = extractStanzaIdInBrowser(msg.id);
                                    const chatId =
                                        (msg.chatId && (msg.chatId._serialized || msg.chatId)) ||
                                        (msg.from && (msg.from._serialized || msg.from)) ||
                                        (msg.id && msg.id.remote && (msg.id.remote._serialized || msg.id.remote)) ||
                                        '';
                                    emitRevokedMsg(msgId, msgStanzaId, chatId, 'revoked');
                                }
                            } catch (e) {}
                        });
                        msgStore.on('remove', (msg) => {
                            try {
                                if (!msg || msg.fromMe || msg.isSentByMe || (msg.id && msg.id.fromMe)) return;
                                const msgId = (msg.id && (msg.id._serialized || (typeof msg.id === 'string' ? msg.id : ''))) || '';
                                const msgStanzaId = extractStanzaIdInBrowser(msg.id);
                                const chatId =
                                    (msg.chatId && (msg.chatId._serialized || msg.chatId)) ||
                                    (msg.from && (msg.from._serialized || msg.from)) ||
                                    (msg.id && msg.id.remote && (msg.id.remote._serialized || msg.id.remote)) ||
                                    '';
                                emitRevokedMsg(msgId, msgStanzaId, chatId, 'remove');
                            } catch (e) {}
                        });
                    }
                } catch (e) {}
            }

            const isAuthed = await window.WPP.conn.isAuthenticated();
            if (isAuthed) {
                window.nodeOnReady();
            } else {
                const authCode = await window.WPP.conn.getAuthCode();
                if (authCode && authCode.fullCode) {
                    window.nodeOnQrCode(authCode.fullCode);
                } else {
                    const domEl = document.querySelector('div[data-ref]') || document.querySelector('[data-ref]');
                    if (domEl) {
                        const ref = domEl.getAttribute('data-ref');
                        if (ref) window.nodeOnQrCode(ref);
                    }
                }
            }

            return true;
        }, browserMessageVisibilityHelper, browserMentionHelper, configuredAgentName);
    } catch (e) {
        return false;
    }
}

function scheduleClientRetry(delayMs = 5000) {
    if (isShuttingDown || retryTimeout) return;
    console.log(`Scheduling WhatsApp browser client retry in ${Math.round(delayMs / 1000)}s...`);
    retryTimeout = setTimeout(() => {
        retryTimeout = null;
        if (!isShuttingDown) {
            if (require.main === module) {
    startClient();
}
        }
    }, delayMs);
}

async function startClient() {
    if (isShuttingDown || isInitializing) return;
    isInitializing = true;
    if (retryTimeout) {
        clearTimeout(retryTimeout);
        retryTimeout = null;
    }
    if (checkInterval) {
        clearInterval(checkInterval);
        checkInterval = null;
    }

    console.log('Starting WhatsApp Client with WPPConnect (WA-JS)...');

    const puppeteerArgs = [
        '--disable-dev-shm-usage',
        '--disable-accelerated-2d-canvas',
        '--no-first-run',
        '--no-zygote',
        '--disable-gpu',
        '--aggressive-cache-discard'
    ];
    if (!canUseChromiumSandbox()) {
        puppeteerArgs.unshift('--no-sandbox', '--disable-setuid-sandbox');
    }

    if (process.env.PUPPETEER_CACHE_DIR) {
        ensureExecutablePermissions(process.env.PUPPETEER_CACHE_DIR);
    }

    const exe = findChromeExecutable();
    if (exe) {
        console.log(`Using discovered Chrome executable: ${exe}`);
        ensureExecutablePermissions(path.dirname(exe));
    }

    // Close any previous partial browser instance before cleaning profile locks
    if (browser) {
        try {
            await browser.close();
        } catch (e) {}
        browser = null;
        page = null;
    }

    // Clean any orphaned Chromium profile locks from previous runs.
    // Note: On Linux, SingletonLock/SingletonCookie/SingletonSocket are dangling symlinks
    // for which fs.existsSync() returns false! Remove them unconditionally.
    for (const lockFileName of ['SingletonLock', 'SingletonCookie', 'SingletonSocket']) {
        const lockPath = path.join(sessionDir, lockFileName);
        try {
            fs.rmSync(lockPath, { force: true });
        } catch (e) {
            try {
                fs.unlinkSync(lockPath);
            } catch (e2) {}
        }
    }

    try {
        const _puppeteer = puppeteer || require('puppeteer');
        const launchedBrowser = await _puppeteer.launch({
            executablePath: exe || undefined,
            headless: true,
            userDataDir: sessionDir,
            args: puppeteerArgs
        });
        browser = launchedBrowser;
        lastInitError = null;

        launchedBrowser.on('disconnected', () => {
            if (isShuttingDown || browser !== launchedBrowser) return;
            console.error('WhatsApp headless browser disconnected unexpectedly. Recovering...');
            browser = null;
            page = null;
            isReady = false;
            currentQR = null;
            if (checkInterval) {
                clearInterval(checkInterval);
                checkInterval = null;
            }
            scheduleClientRetry(5000);
        });

        const pages = await browser.pages();
        page = pages.length > 0 ? pages[0] : await browser.newPage();

        await page.setUserAgent({
            userAgent: 'Mozilla/5.0 (X-UA-Compatible; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36'
        });

        let lastProgressTime = Date.now();

        // Expose Node bridge callbacks to the browser context
        await page.exposeFunction('nodeOnQrCode', (qr) => {
            if (qr) {
                lastProgressTime = Date.now();
            }
            if (qr && qr !== currentQR) {
                currentQR = qr;
                console.log('QR Code received. Scan with your phone:');
                qrcode.generate(qr, { small: true });
            }
        });

        await page.exposeFunction('nodeOnAuthenticated', () => {
            lastProgressTime = Date.now();
            console.log('WhatsApp Client is authenticated!');
        });

        await page.exposeFunction('nodeOnReady', () => {
            lastProgressTime = Date.now();
            if (!isReady) {
                console.log('WhatsApp Client is ready! Bridge is fully active.');
            }
            currentQR = null;
            isReady = true;
        });

        await page.exposeFunction('nodeOnMsgReceived', (payload) => {
            console.log(`[MSG_RECEIVED_JSON] ${payload}`);
        });

        await page.exposeFunction('nodeOnMsgRevoked', (payload) => {
            console.log(`[MSG_REVOKED_JSON] ${payload}`);
        });

        // Pre-evaluate WA-JS on every page reload
        const initialWaJsCode = getWaJsSource();
        await page.evaluateOnNewDocument(initialWaJsCode);

        console.log('Navigating to https://web.whatsapp.com ...');
        await page.goto('https://web.whatsapp.com', {
            waitUntil: 'domcontentloaded',
            timeout: 60000
        });
        lastProgressTime = Date.now();

        // Continuous QR code, authentication, and listener attachment polling interval
        checkInterval = setInterval(async () => {
            if (isShuttingDown || !page) {
                return;
            }
            try {
                await ensureListenersAttached();

                const state = await page.evaluate(async () => {
                    // 1. Check if WPP ready / authenticated
                    if (typeof window.WPP !== 'undefined' && window.WPP.conn) {
                        const isAuthed = await window.WPP.conn.isAuthenticated();
                        if (isAuthed) {
                            return { ready: true, qr: null };
                        }
                        const code = await window.WPP.conn.getAuthCode();
                        if (code && code.fullCode) {
                            return { ready: false, qr: code.fullCode };
                        }
                        if (typeof window.WPP.conn.refreshQR === 'function') {
                            try {
                                await window.WPP.conn.refreshQR();
                            } catch (e) {}
                        }
                    }

                    // 2. Check DOM data-ref fallback
                    const domEl = document.querySelector('div[data-ref]') || document.querySelector('[data-ref]');
                    if (domEl) {
                        const ref = domEl.getAttribute('data-ref');
                        if (ref) return { ready: false, qr: ref };
                    }

                    // 3. Click QR reload button if QR code expired on page
                    const reloadBtn = document.querySelector('[data-testid="refresh-large"]') ||
                        Array.from(document.querySelectorAll('button, div[role="button"]')).find(
                            el => el.textContent && el.textContent.toLowerCase().includes('reload')
                        );
                    if (reloadBtn && typeof reloadBtn.click === 'function') {
                        try {
                            reloadBtn.click();
                        } catch (e) {}
                    }

                    return { ready: false, qr: null };
                });

                if (state) {
                    if (state.ready) {
                        lastProgressTime = Date.now();
                        if (!isReady) {
                            console.log('WhatsApp Client is ready! Bridge is fully active.');
                        }
                        isReady = true;
                        currentQR = null;
                    } else if (state.qr) {
                        lastProgressTime = Date.now();
                        if (state.qr !== currentQR) {
                            currentQR = state.qr;
                            isReady = false;
                            console.log('QR Code received. Scan with your phone:');
                            qrcode.generate(state.qr, { small: true });
                        }
                    } else if (!isReady && !currentQR && (Date.now() - lastProgressTime > 60000)) {
                        lastProgressTime = Date.now();
                        console.log('WhatsApp Web produced neither session nor QR for 60s; reloading page...');
                        await page.goto('https://web.whatsapp.com', {
                            waitUntil: 'domcontentloaded',
                            timeout: 60000
                        });
                        await injectWaJs();
                        await ensureListenersAttached();
                    }
                }
            } catch (e) {}
        }, 2000);

        // Loop to ensure WA-JS is injected and event listeners are active on startup
        let injected = false;
        for (let i = 0; i < 30; i++) {
            if (isShuttingDown) break;
            try {
                injected = await ensureListenersAttached();
                if (injected) {
                    break;
                }
            } catch (e) {
                // Page might still be loading Webpack scripts
            }
            await new Promise(r => setTimeout(r, 2000));
        }

        if (!injected && !isShuttingDown) {
            console.log('Attempting direct WA-JS evaluation injection...');
            await injectWaJs();
            await ensureListenersAttached();
        }

    } catch (err) {
        lastInitError = err && err.message ? err.message : String(err);
        console.error('Failed to initialize WhatsApp browser client:', err);
        isReady = false;
        currentQR = null;
        if (checkInterval) {
            clearInterval(checkInterval);
            checkInterval = null;
        }
        if (browser) {
            try {
                await browser.close();
            } catch (e) {}
            browser = null;
            page = null;
        }
        scheduleClientRetry(5000);
    } finally {
        isInitializing = false;
    }
}

if (require.main === module) {
    startClient();
}

// --- Helper Functions in Node ---

async function forceShutdown() {
    console.log('Initiating shutdown...');
    isShuttingDown = true;
    if (retryTimeout) {
        clearTimeout(retryTimeout);
        retryTimeout = null;
    }
    if (checkInterval) {
        clearInterval(checkInterval);
        checkInterval = null;
    }
    try {
        if (browser) {
            await browser.close();
        }
    } catch (e) {
        console.error('Error during browser close:', e);
    }
    process.exit(0);
}

// In-browser target resolution helper stringified
const browserResolveTarget = `
function serializeTargetWidInBrowser(w) {
    if (!w) return '';
    if (typeof w === 'string') return w.trim();
    if (typeof w._serialized === 'string' && w._serialized.trim()) return w._serialized.trim();
    if (w.id) {
        const idStr = String(w.id).trim();
        if (idStr.includes('@')) return idStr;
        if (w.server) return idStr + '@' + String(w.server).trim();
        return idStr;
    }
    if (w.user && w.server) return String(w.user).trim() + '@' + String(w.server).trim();
    return '';
}

function normalizeTargetWidInBrowser(raw) {
    let s = serializeTargetWidInBrowser(raw);
    if (!s) return '';
    if (s.includes('@s.whatsapp.net')) {
        s = s.replace(/@s\\.whatsapp\\.net$/i, '@c.us');
    }
    if (s.endsWith('@c.us') || s.endsWith('@lid')) {
        const atIdx = s.indexOf('@');
        const userPart = s.slice(0, atIdx).split(':')[0];
        s = userPart + s.slice(atIdx);
    }
    return s;
}

async function resolveExistingChatIdInBrowser(candidateId) {
    const rawId = serializeTargetWidInBrowser(candidateId);
    const normId = normalizeTargetWidInBrowser(candidateId);
    if (!rawId && !normId) return null;

    const tryGetChat = async (idToTry) => {
        if (!idToTry || !window.WPP || !window.WPP.chat || typeof window.WPP.chat.get !== 'function') {
            return null;
        }
        try {
            const chat = await window.WPP.chat.get(idToTry);
            if (chat) {
                return serializeTargetWidInBrowser(chat.id) || idToTry;
            }
        } catch (e) {}
        return null;
    };

    const direct = (await tryGetChat(rawId)) || (normId !== rawId ? await tryGetChat(normId) : null);
    if (direct) return direct;

    // Map between @c.us and @lid when WhatsApp Web migrated the chat JID
    const lookupId = normId || rawId;
    if (lookupId.endsWith('@c.us') || lookupId.endsWith('@lid')) {
        try {
            if (window.WPP && window.WPP.contact && typeof window.WPP.contact.getPnLidEntry === 'function') {
                const entry = await window.WPP.contact.getPnLidEntry(lookupId);
                if (entry) {
                    const entryWid = (w, fallbackServer) => {
                        if (!w) return '';
                        if (typeof w === 'string') {
                            const t = w.trim();
                            return t.includes('@') ? normalizeTargetWidInBrowser(t) : (fallbackServer ? t + '@' + fallbackServer : t);
                        }
                        if (typeof w._serialized === 'string' && w._serialized.trim()) {
                            return normalizeTargetWidInBrowser(w._serialized);
                        }
                        if (w.id) {
                            const idStr = String(w.id).trim();
                            if (idStr.includes('@')) return normalizeTargetWidInBrowser(idStr);
                            const srv = w.server || fallbackServer;
                            return srv ? (idStr + '@' + srv) : idStr;
                        }
                        if (w.user) {
                            const srv = w.server || fallbackServer;
                            return srv ? (String(w.user).trim() + '@' + srv) : String(w.user).trim();
                        }
                        return '';
                    };
                    const siblings = [
                        entryWid(entry.lid, 'lid'),
                        entryWid(entry.phoneNumber, 'c.us')
                    ].filter(Boolean);
                    for (const sib of siblings) {
                        if (sib === rawId || sib === normId) continue;
                        const found = await tryGetChat(sib);
                        if (found) return found;
                    }
                }
            }
        } catch (e) {}
    }

    return null;
}

async function resolveTargetInBrowser(target) {
    if (!target || typeof target !== 'string') return null;
    const trimmed = target.trim();
    if (!trimmed) return null;

    // 0. Explicit JID handling (including @lid and @s.whatsapp.net)
    if (trimmed.includes('@g.us') || trimmed.includes('@newsletter')) {
        return trimmed;
    }
    if (trimmed.includes('@c.us') || trimmed.includes('@s.whatsapp.net') || trimmed.includes('@lid')) {
        const normalized = normalizeTargetWidInBrowser(trimmed);
        const existing = await resolveExistingChatIdInBrowser(normalized);
        return existing || normalized;
    }

    // 1. Clean number matching
    let cleanInput = trimmed.replace(/[^\\d+]/g, '');
    if (cleanInput.startsWith('0') && cleanInput.length === 10) {
        cleanInput = '27' + cleanInput.substring(1);
    }
    cleanInput = cleanInput.replace(/\\+/g, '');

    const matchesPhoneDigits = (val) => {
        if (!val || cleanInput.length < 7) return false;
        const digits = String(val).replace(/[^\\d]/g, '');
        if (digits.length < 7) return false;
        return digits === cleanInput || digits.endsWith(cleanInput) || cleanInput.endsWith(digits);
    };

    let contacts = [];
    try {
        if (window.WPP && window.WPP.contact && typeof window.WPP.contact.list === 'function') {
            contacts = (await window.WPP.contact.list()) || [];
        }
    } catch (e) {}

    let chats = [];
    try {
        if (window.WPP && window.WPP.chat && typeof window.WPP.chat.list === 'function') {
            chats = (await window.WPP.chat.list()) || [];
        }
    } catch (e) {}

    // Direct phone matching (preferring an existing chat, including @lid chats mapped via getPnLidEntry)
    if (cleanInput.length >= 7) {
        const directExisting = await resolveExistingChatIdInBrowser(cleanInput + '@c.us');
        if (directExisting) {
            return directExisting;
        }

        const phoneContacts = contacts.filter(c => {
            if (!c) return false;
            const user = (c.id && c.id.user) || '';
            const pn = (c.phoneNumber && c.phoneNumber.user) || '';
            return matchesPhoneDigits(user) || matchesPhoneDigits(pn);
        });

        for (const c of phoneContacts) {
            const cid = serializeTargetWidInBrowser(c.id);
            if (!cid) continue;
            const existing = await resolveExistingChatIdInBrowser(cid);
            if (existing) return existing;
        }

        let existsWid = null;
        try {
            if (window.WPP && window.WPP.contact && typeof window.WPP.contact.queryExists === 'function') {
                const exists = await window.WPP.contact.queryExists(cleanInput + '@c.us');
                if (exists && exists.wid) {
                    existsWid = serializeTargetWidInBrowser(exists.wid);
                    const existing = await resolveExistingChatIdInBrowser(existsWid);
                    if (existing) return existing;
                }
            }
        } catch (e) {}

        for (const chat of chats) {
            if (!chat || !chat.id) continue;
            const chatUser = chat.id.user || '';
            const chatPn = (chat.contact && chat.contact.phoneNumber && chat.contact.phoneNumber.user) || '';
            if (matchesPhoneDigits(chatUser) || matchesPhoneDigits(chatPn)) {
                return serializeTargetWidInBrowser(chat.id);
            }
        }

        if (phoneContacts.length > 0) {
            const preferred = phoneContacts.find(c => serializeTargetWidInBrowser(c.id).endsWith('@c.us')) || phoneContacts[0];
            const cid = serializeTargetWidInBrowser(preferred.id);
            if (cid) return cid;
        }
        if (existsWid) {
            return existsWid;
        }
    }

    // 2. Name / pushname / chat title matching
    const lowerTarget = trimmed.toLowerCase();
    const scoreNameMatch = (candidate) => {
        if (!candidate || typeof candidate !== 'string') return -1;
        const cTrim = candidate.trim();
        if (!cTrim) return -1;
        if (cTrim === trimmed) return 0;
        const cLower = cTrim.toLowerCase();
        if (cLower === lowerTarget) return 1;
        if (cLower.startsWith(lowerTarget + ' ') || cLower.endsWith(' ' + lowerTarget) || cLower.includes(' ' + lowerTarget + ' ')) {
            return 2;
        }
        if (cLower.includes(lowerTarget)) return 3;
        return -1;
    };

    const bestScoreForLabels = (labels) => {
        let best = -1;
        for (const lbl of labels) {
            const s = scoreNameMatch(lbl);
            if (s !== -1 && (best === -1 || s < best)) {
                best = s;
            }
        }
        return best;
    };

    const chatById = new Map();
    for (const chat of chats) {
        const cid = serializeTargetWidInBrowser(chat && chat.id);
        if (cid) chatById.set(cid, chat);
    }

    const candidateMap = new Map();
    const recordCandidate = (chatId, hasChat, tier, recency) => {
        if (!chatId) return;
        const isGroup = chatId.endsWith('@g.us');
        const prev = candidateMap.get(chatId);
        if (!prev) {
            candidateMap.set(chatId, { chatId, hasChat, tier, isGroup, recency: Number(recency) || 0 });
            return;
        }
        const mergedHasChat = prev.hasChat || hasChat;
        const mergedTier = Math.min(prev.tier, tier);
        const mergedRecency = Math.max(prev.recency, Number(recency) || 0);
        candidateMap.set(chatId, { chatId, hasChat: mergedHasChat, tier: mergedTier, isGroup, recency: mergedRecency });
    };

    // Search existing chats (groups + DMs)
    for (const chat of chats) {
        if (!chat || !chat.id) continue;
        const cid = serializeTargetWidInBrowser(chat.id);
        if (!cid || cid === 'status@broadcast') continue;
        const cObj = chat.contact || {};
        const score = bestScoreForLabels([
            chat.name,
            chat.formattedTitle,
            cObj.name,
            cObj.pushname,
            cObj.shortName,
            cObj.formattedName
        ]);
        if (score !== -1) {
            recordCandidate(cid, true, score, chat.t || 0);
        }
    }

    // Search contacts and promote any that map to an existing chat (including @lid chats)
    for (const c of contacts) {
        if (!c || !c.id) continue;
        const score = bestScoreForLabels([c.name, c.pushname, c.shortName, c.formattedName]);
        if (score === -1) continue;
        const rawCid = serializeTargetWidInBrowser(c.id);
        if (!rawCid) continue;
        const existingCid = await resolveExistingChatIdInBrowser(rawCid);
        if (existingCid) {
            const chatObj = chatById.get(existingCid);
            recordCandidate(existingCid, true, score, (chatObj && chatObj.t) || 0);
        } else {
            recordCandidate(rawCid, false, score, 0);
        }
    }

    if (candidateMap.size > 0) {
        const ranked = Array.from(candidateMap.values()).sort((a, b) => {
            if (a.hasChat !== b.hasChat) return a.hasChat ? -1 : 1;
            if (a.tier !== b.tier) return a.tier - b.tier;
            if (a.tier >= 2 && a.isGroup !== b.isGroup) return a.isGroup ? 1 : -1;
            if (a.recency !== b.recency) return b.recency - a.recency;
            if (!a.hasChat) {
                const aCus = a.chatId.endsWith('@c.us');
                const bCus = b.chatId.endsWith('@c.us');
                if (aCus !== bCus) return aCus ? -1 : 1;
            }
            return 0;
        });
        return ranked[0].chatId;
    }

    if (cleanInput.length >= 7) {
        return cleanInput + '@c.us';
    }

    return null;
}
`;

// Helper to serialize messages in browser context
const browserSerializeMessage = `
async function serializeMsgInBrowser(msg, chat) {
    let senderName = 'Unknown';
    if (msg.notifyName) {
        senderName = msg.notifyName;
    } else if (msg.author) {
        try {
            const contact = await window.WPP.contact.get(msg.author);
            senderName = contact.name || contact.pushname || (msg.author._serialized || msg.author);
        } catch (e) {
            senderName = msg.author._serialized || msg.author;
        }
    } else if (msg.from) {
        try {
            const contact = await window.WPP.contact.get(msg.from);
            senderName = contact.name || contact.pushname || (msg.from._serialized || msg.from);
        } catch (e) {
            senderName = msg.from._serialized || msg.from;
        }
    }

    const chatIdStr = (chat && chat.id && (chat.id._serialized || chat.id)) || (msg.chatId && (msg.chatId._serialized || msg.chatId)) || '';
    const fromStr = (msg.from && (msg.from._serialized || msg.from)) || '';
    const authorStr = (msg.author && (msg.author._serialized || msg.author)) || fromStr;
    const isGroup = chatIdStr.endsWith('@g.us');

    let senderNumber = null;
    let authorToUse = isGroup ? authorStr : fromStr;
    if (authorToUse && authorToUse.includes('@c.us')) {
        senderNumber = authorToUse.split('@')[0];
    } else if (authorToUse && authorToUse.includes('@lid')) {
        try {
            const entry = await window.WPP.contact.getPnLidEntry(authorToUse);
            if (entry && entry.phoneNumber && entry.phoneNumber.id) {
                senderNumber = entry.phoneNumber.id;
            }
        } catch (e) {}
    }

    const msgIdStr = (msg.id && (msg.id._serialized || msg.id)) || '';
    let msgType = msg.type || 'chat';
    const normalizedType = typeof msgType === 'string' ? msgType.trim().toLowerCase() : '';
    const isLocation = normalizedType === 'location' || normalizedType === 'live_location' || (typeof msg.lat === 'number' && typeof msg.lng === 'number');
    const isContact = normalizedType === 'vcard' || normalizedType === 'multi_vcard' || normalizedType === 'contact';
    const isPoll = normalizedType === 'poll_creation' || Boolean(msg.pollName && Array.isArray(msg.pollOptions) && msg.pollOptions.length > 0);
    const MEDIA_TYPES = ['image', 'video', 'document', 'sticker', 'ptt', 'audio', 'ptv'];
    const isMediaMsg = !isLocation && !isContact && !isPoll && (
        Boolean(msg.hasMedia || msg.isMedia) || MEDIA_TYPES.includes(normalizedType)
    );

    const extractMsgTextField = (field) => {
        const candidates = [
            msg[field],
            msg._data && msg._data[field],
            msg.attributes && msg.attributes[field]
        ];
        try {
            if (typeof msg.get === 'function') {
                candidates.push(msg.get(field));
            }
        } catch (e) {}
        for (const c of candidates) {
            if (typeof c === 'string' && c.trim().length > 0) {
                return c;
            }
        }
        return '';
    };
    const extractedCaption = extractMsgTextField('caption');
    const extractedComment = extractMsgTextField('comment');

    let locationData = null;
    let contactData = null;
    let pollData = null;
    let content = '';

    if (isLocation) {
        msgType = msg.isLive ? 'live_location' : 'location';
        locationData = {
            lat: typeof msg.lat === 'number' ? msg.lat : (msg.lat ? parseFloat(msg.lat) : null),
            lng: typeof msg.lng === 'number' ? msg.lng : (msg.lng ? parseFloat(msg.lng) : null),
            name: msg.loc || '',
            address: msg.address || '',
            comment: extractedComment || extractedCaption || '',
            url: msg.clientUrl || msg.url || '',
            isLive: Boolean(msg.isLive),
            accuracy: msg.accuracy,
            speed: msg.speed,
            degrees: msg.degrees,
            shareDuration: msg.shareDuration
        };

        const details = [];
        if (locationData.lat !== null && locationData.lng !== null) {
            details.push('Latitude: ' + locationData.lat, 'Longitude: ' + locationData.lng);
        }
        if (locationData.name) {
            details.push('Place: ' + locationData.name);
        }
        if (locationData.address) {
            details.push('Address: ' + locationData.address);
        }
        if (locationData.lat !== null && locationData.lng !== null) {
            details.push('Maps: https://maps.google.com/?q=' + locationData.lat + ',' + locationData.lng);
        }
        if (locationData.url) {
            details.push('URL: ' + locationData.url);
        }

        const tag = locationData.isLive ? 'Live Location' : 'Location Pin';
        const locHeader = details.length > 0 ? '[' + tag + ': ' + details.join(' | ') + ']' : '[' + tag + ']';
        const userText = locationData.comment;
        content = userText ? (locHeader + ' ' + userText) : locHeader;
    } else if (isContact) {
        function parseVCardString(vcardStr, fallbackName) {
            if (!vcardStr || typeof vcardStr !== 'string') {
                return fallbackName ? { name: fallbackName, phone: null, phones: [], whatsappId: null, org: null, title: null, email: null, url: null, vcard: null } : null;
            }
            const lines = vcardStr.replace(/\\r\\n/g, '\\n').replace(/\\r/g, '\\n').replace(/\\n[ \\t]/g, '').split('\\n');
            let name = fallbackName || '';
            let phones = [];
            let whatsappId = null;
            let org = '';
            let title = '';
            let email = '';
            let url = '';

            for (const rawLine of lines) {
                const line = rawLine.trim();
                if (!line) continue;
                const colonIdx = line.indexOf(':');
                if (colonIdx === -1) continue;
                const keyPart = line.slice(0, colonIdx);
                const valPart = line.slice(colonIdx + 1).trim();
                const keyUpper = keyPart.toUpperCase();

                if (keyUpper === 'FN' || keyUpper.startsWith('FN;') || keyUpper.startsWith('FN:')) {
                    if (valPart) name = valPart;
                } else if ((keyUpper === 'N' || keyUpper.startsWith('N;')) && !name) {
                    const parts = valPart.split(';').filter(Boolean);
                    if (parts.length >= 2) name = parts[1] + ' ' + parts[0];
                    else if (parts.length === 1) name = parts[0];
                } else if (keyUpper === 'TEL' || keyUpper.startsWith('TEL;') || keyUpper.startsWith('TEL:')) {
                    if (valPart) phones.push(valPart);
                    const waidMatch = keyPart.match(/waid=(\\d+)/i);
                    if (waidMatch && !whatsappId) {
                        whatsappId = waidMatch[1] + '@c.us';
                    }
                } else if (keyUpper === 'ORG' || keyUpper.startsWith('ORG;')) {
                    org = valPart.replace(/;/g, ' ').trim();
                } else if (keyUpper === 'TITLE' || keyUpper.startsWith('TITLE;')) {
                    title = valPart;
                } else if (keyUpper === 'EMAIL' || keyUpper.startsWith('EMAIL;')) {
                    email = valPart;
                } else if (keyUpper === 'URL' || keyUpper.startsWith('URL;')) {
                    url = valPart;
                }
            }

            const primaryPhone = phones[0] || null;
            if (!whatsappId && primaryPhone) {
                const cleanDigits = primaryPhone.replace(/[^\\d]/g, '');
                if (cleanDigits.length >= 7) {
                    whatsappId = cleanDigits + '@c.us';
                }
            }

            return {
                name: name || 'Unknown Contact',
                phone: primaryPhone,
                phones: phones,
                whatsappId: whatsappId,
                org: org || null,
                title: title || null,
                email: email || null,
                url: url || null,
                vcard: vcardStr
            };
        }

        let parsedContacts = [];
        if (msg.vcardList && Array.isArray(msg.vcardList) && msg.vcardList.length > 0) {
            for (const item of msg.vcardList) {
                const vcardStr = (item && typeof item === 'object') ? (item.vcard || '') : (typeof item === 'string' ? item : '');
                const fallbackName = (item && typeof item === 'object') ? (item.displayName || item.name || '') : '';
                const parsed = parseVCardString(vcardStr, fallbackName);
                if (parsed) parsedContacts.push(parsed);
            }
        } else if (msg.body && typeof msg.body === 'string' && msg.body.includes('BEGIN:VCARD')) {
            const chunks = msg.body.split(/(?=BEGIN:VCARD)/i).filter(c => c.trim().length > 0);
            for (const chunk of chunks) {
                const parsed = parseVCardString(chunk, msg.vcardFormattedName);
                if (parsed) parsedContacts.push(parsed);
            }
        } else if (msg.vcardFormattedName) {
            parsedContacts.push({
                name: msg.vcardFormattedName,
                phone: null,
                phones: [],
                whatsappId: null,
                org: null,
                title: null,
                email: null,
                url: null,
                vcard: null
            });
        }

        contactData = parsedContacts;
        if (contactData.length === 1) {
            const c = contactData[0];
            const details = [];
            if (c.name) details.push('Name: ' + c.name);
            if (c.phone) details.push('Phone: ' + c.phone);
            if (c.whatsappId) details.push('WhatsApp ID: ' + c.whatsappId);
            if (c.org) details.push('Org: ' + c.org);
            if (c.title) details.push('Title: ' + c.title);
            if (c.email) details.push('Email: ' + c.email);
            if (c.url) details.push('URL: ' + c.url);
            const cardHeader = details.length > 0 ? '[Contact Card: ' + details.join(' | ') + ']' : '[Contact Card]';
            const userText = extractedComment || extractedCaption || '';
            content = userText ? (cardHeader + ' ' + userText) : cardHeader;
        } else if (contactData.length > 1) {
            const summaries = contactData.map((c, i) => {
                const parts = [];
                if (c.name) parts.push('Name: ' + c.name);
                if (c.phone) parts.push('Phone: ' + c.phone);
                if (c.whatsappId) parts.push('WhatsApp ID: ' + c.whatsappId);
                if (c.org) parts.push('Org: ' + c.org);
                return (i + 1) + '. ' + parts.join(' | ');
            });
            const cardHeader = '[Contact Cards (' + contactData.length + '): ' + summaries.join(' ; ') + ']';
            const userText = extractedComment || extractedCaption || '';
            content = userText ? (cardHeader + ' ' + userText) : cardHeader;
        } else {
            content = '[Contact Card]';
        }
    } else if (isPoll) {
        msgType = 'poll_creation';
        const pollName = msg.pollName || msg.body || extractedCaption || 'Untitled Poll';
        const rawOptions = Array.isArray(msg.pollOptions)
            ? msg.pollOptions
            : (msg.pollOptions && typeof msg.pollOptions.toArray === 'function' ? msg.pollOptions.toArray() : []);

        const normalizedOptions = rawOptions.map((opt, idx) => ({
            localId: (opt && typeof opt.localId === 'number') ? opt.localId : idx,
            name: (opt && opt.name != null) ? String(opt.name) : ('Option ' + idx),
            voteCount: 0,
            voters: [],
            votedByMe: false
        }));

        const serWid = (w) => (w && (w._serialized || (typeof w === 'string' ? w : (w.id || '')))) || '';
        const myIds = new Set();
        try { myIds.add(serWid(window.WPP.conn.getMyUserId())); } catch (e) {}
        try { if (window.WPP.conn.getMyUserLid) myIds.add(serWid(window.WPP.conn.getMyUserLid())); } catch (e) {}
        myIds.delete('');

        const voterMap = new Map();

        try {
            const h = window.WPP.loader && window.WPP.loader.loadModule && window.WPP.loader.loadModule('WAWebAddonHydrationUtils');
            const mt = window.WPP.loader && window.WPP.loader.loadModule && window.WPP.loader.loadModule('WAWebMsgType');
            if (h && typeof h.hydrateAddons === 'function' && msg.id) {
                await h.hydrateAddons({
                    ids: [msg.id],
                    hydrationType: (mt && mt.MSG_TYPE && mt.MSG_TYPE.POLL_UPDATE) || 'poll_update'
                });
            }
        } catch (e) {}

        try {
            if (window.WPP.chat && typeof window.WPP.chat.getVotes === 'function' && msgIdStr) {
                const voteRes = await window.WPP.chat.getVotes(msgIdStr);
                if (voteRes && Array.isArray(voteRes.votes)) {
                    for (const v of voteRes.votes) {
                        if (!v) continue;
                        const sId = serWid(v.sender);
                        if (!sId) continue;
                        const voterKey = myIds.has(sId) ? '__ME__' : sId;
                        const ts = Number(v.timestamp || v.senderTimestampMs || 0);
                        let localIds = [];
                        if (Array.isArray(v.selectedOptionLocalIds)) {
                            localIds = v.selectedOptionLocalIds.filter(x => typeof x === 'number');
                        } else if (Array.isArray(v.selectedOptions)) {
                            localIds = v.selectedOptions.filter(Boolean).map(o => typeof o === 'object' ? o.localId : Number(o)).filter(x => !isNaN(x));
                        }
                        const existing = voterMap.get(voterKey);
                        if (!existing || ts >= existing.timestamp) {
                            voterMap.set(voterKey, { senderId: sId, timestamp: ts, selectedLocalIds: localIds });
                        }
                    }
                }
            }
        } catch (e) {}

        try {
            const pvc = window.WPP.loader && window.WPP.loader.loadModule && window.WPP.loader.loadModule('WAWebPollsPollVoteCollection');
            if (pvc && pvc.PollVoteCollection && typeof pvc.PollVoteCollection.getForParentAddressingModeInsensitive === 'function' && msg.id) {
                const cols = pvc.PollVoteCollection.getForParentAddressingModeInsensitive([msg.id]);
                const col = Array.isArray(cols) ? cols[0] : null;
                const arr = col && typeof col.toArray === 'function' ? col.toArray() : [];
                for (const v of arr) {
                    if (!v) continue;
                    const sId = serWid(v.sender);
                    if (!sId) continue;
                    const voterKey = myIds.has(sId) ? '__ME__' : sId;
                    const ts = Number(v.senderTimestampMs || v.timestamp || 0);
                    const localIds = Array.isArray(v.selectedOptionLocalIds) ? v.selectedOptionLocalIds.filter(x => typeof x === 'number') : [];
                    const existing = voterMap.get(voterKey);
                    if (!existing || ts >= existing.timestamp) {
                        voterMap.set(voterKey, { senderId: sId, timestamp: ts, selectedLocalIds: localIds });
                    }
                }
            }
        } catch (e) {}

        const optionById = new Map(normalizedOptions.map(o => [o.localId, o]));
        let activeVotersCount = 0;
        let myVotedOptionIds = [];

        for (const [voterKey, voteEntry] of voterMap.entries()) {
            if (!voteEntry.selectedLocalIds || voteEntry.selectedLocalIds.length === 0) continue;
            activeVotersCount++;
            const isMe = voterKey === '__ME__' || myIds.has(voteEntry.senderId);
            let voterLabel = isMe ? 'You' : '';
            if (!isMe && voteEntry.senderId) {
                try {
                    const entry = await window.WPP.contact.getPnLidEntry(voteEntry.senderId);
                    if (entry && entry.contact) {
                        voterLabel = entry.contact.name || entry.contact.pushname || entry.contact.shortName || '';
                    }
                } catch (e) {}
                if (!voterLabel) {
                    try {
                        const c = await window.WPP.contact.get(voteEntry.senderId);
                        if (c) {
                            voterLabel = c.name || c.pushname || c.shortName || c.formattedName || '';
                        }
                    } catch (e) {}
                }
                if (!voterLabel) {
                    voterLabel = voteEntry.senderId.split('@')[0];
                }
            }
            for (const lid of voteEntry.selectedLocalIds) {
                const opt = optionById.get(lid);
                if (opt) {
                    opt.voteCount++;
                    if (voterLabel) opt.voters.push(voterLabel);
                    if (isMe) {
                        opt.votedByMe = true;
                        if (!myVotedOptionIds.includes(lid)) {
                            myVotedOptionIds.push(lid);
                        }
                    }
                }
            }
        }

        const rawSelectable = typeof msg.pollSelectableOptionsCount === 'number' ? msg.pollSelectableOptionsCount : 0;
        const allowMultiple = rawSelectable !== 1;
        const typeLabel = rawSelectable === 1
            ? 'Single Choice (max 1)'
            : (rawSelectable > 1 ? 'Multiple Choice (max ' + rawSelectable + ')' : 'Multiple Choice');

        const optionSummaries = normalizedOptions.map(o => {
            const voteWord = o.voteCount === 1 ? '1 vote' : (o.voteCount + ' votes');
            const voterDetail = o.voters.length > 0 ? (voteWord + ': ' + o.voters.join(', ')) : voteWord;
            return '[' + o.localId + '] "' + o.name + '" (' + voterDetail + ')';
        });

        const myVoteSummary = myVotedOptionIds.length > 0
            ? myVotedOptionIds.map(id => {
                  const o = optionById.get(id);
                  return o ? ('[' + o.localId + '] "' + o.name + '"') : ('[' + id + ']');
              }).join(', ')
            : 'None';

        pollData = {
            question: pollName,
            selectableOptionsCount: rawSelectable,
            allowMultipleAnswers: allowMultiple,
            invalidated: Boolean(msg.pollInvalidated),
            totalVoters: activeVotersCount,
            myVotes: myVotedOptionIds,
            options: normalizedOptions
        };

        content = '[Poll: "' + pollName + '" | Type: ' + typeLabel + ' | Options: ' + optionSummaries.join(' ; ') + ' | Your Vote: ' + myVoteSummary + ']';
    } else if (isMediaMsg) {
        if (!normalizedType || normalizedType === 'chat') {
            msgType = 'document';
        } else {
            msgType = normalizedType;
        }
        content = extractedCaption || extractedComment || '';
    } else {
        content = (typeof msg.body === 'string' ? msg.body : '') || extractedCaption || '';
    }

    const hasMedia = isMediaMsg;

    let reactionsData = [];
    if (msgIdStr) {
        const serReactionWid = (w) => (w && (w._serialized || (typeof w === 'string' ? w : (w.id || '')))) || '';
        const myReactionIds = new Set();
        try {
            if (window.WPP && window.WPP.conn && typeof window.WPP.conn.getMyUserId === 'function') {
                myReactionIds.add(serReactionWid(window.WPP.conn.getMyUserId()));
            }
        } catch (e) {}
        try {
            if (window.WPP && window.WPP.conn && typeof window.WPP.conn.getMyUserLid === 'function') {
                myReactionIds.add(serReactionWid(window.WPP.conn.getMyUserLid()));
            }
        } catch (e) {}
        myReactionIds.delete('');

        const resolveReactionSenderLabel = async (rawSender) => {
            const sid = serReactionWid(rawSender);
            if (!sid) return '';
            if (myReactionIds.has(sid)) return 'You';
            let label = '';
            try {
                if (window.WPP && window.WPP.contact && typeof window.WPP.contact.getPnLidEntry === 'function') {
                    const entry = await window.WPP.contact.getPnLidEntry(sid);
                    if (entry && entry.contact) {
                        label = entry.contact.name || entry.contact.pushname || entry.contact.shortName || '';
                    }
                }
            } catch (e) {}
            if (!label) {
                try {
                    if (window.WPP && window.WPP.contact && typeof window.WPP.contact.get === 'function') {
                        const c = await window.WPP.contact.get(sid);
                        if (c) {
                            label = c.name || c.pushname || c.shortName || c.formattedName || '';
                        }
                    }
                } catch (e) {}
            }
            if (!label) {
                label = sid.split('@')[0];
            }
            return label;
        };

        try {
            if (msg.id && msg.hasReaction !== false) {
                const h = window.WPP && window.WPP.loader && window.WPP.loader.loadModule && window.WPP.loader.loadModule('WAWebAddonHydrationUtils');
                const mt = window.WPP && window.WPP.loader && window.WPP.loader.loadModule && window.WPP.loader.loadModule('WAWebMsgType');
                if (h && typeof h.hydrateAddons === 'function') {
                    await h.hydrateAddons({
                        ids: [msg.id],
                        hydrationType: (mt && mt.MSG_TYPE && mt.MSG_TYPE.REACTION) || 'reaction'
                    });
                }
            }
        } catch (e) {}

        try {
            if (window.WPP && window.WPP.chat && typeof window.WPP.chat.getReactions === 'function') {
                const rxRes = await window.WPP.chat.getReactions(msgIdStr);
                const rawGroups = (rxRes && Array.isArray(rxRes.reactions)) ? rxRes.reactions : [];
                const emojiMap = new Map();

                for (const grp of rawGroups) {
                    if (!grp) continue;
                    const groupEmoji = typeof grp.aggregateEmoji === 'string' ? grp.aggregateEmoji.trim() : '';
                    const rawSenders = Array.isArray(grp.senders) ? grp.senders : [];
                    if (rawSenders.length > 0) {
                        for (const s of rawSenders) {
                            if (!s) continue;
                            if (typeof s.reactionText === 'string' && !s.reactionText.trim()) {
                                continue;
                            }
                            const emoji = (typeof s.reactionText === 'string')
                                ? s.reactionText.trim()
                                : groupEmoji;
                            if (!emoji) continue;
                            if (!emojiMap.has(emoji)) {
                                emojiMap.set(emoji, { emoji: emoji, senders: [], hasReactionByMe: false, count: 0 });
                            }
                            const bucket = emojiMap.get(emoji);
                            const sid = serReactionWid(s.sender || s.senderUserJid);
                            const isMe = Boolean(sid && myReactionIds.has(sid));
                            if (isMe) bucket.hasReactionByMe = true;
                            const senderLabel = await resolveReactionSenderLabel(s.sender || s.senderUserJid);
                            if (senderLabel && !bucket.senders.includes(senderLabel)) {
                                bucket.senders.push(senderLabel);
                            }
                            bucket.count = Math.max(bucket.count + 1, bucket.senders.length);
                        }
                    } else if (groupEmoji) {
                        if (!emojiMap.has(groupEmoji)) {
                            emojiMap.set(groupEmoji, {
                                emoji: groupEmoji,
                                senders: grp.hasReactionByMe ? ['You'] : [],
                                hasReactionByMe: Boolean(grp.hasReactionByMe),
                                count: grp.hasReactionByMe ? 1 : 0
                            });
                        }
                    }
                }

                if (rxRes && rxRes.reactionByMe && typeof rxRes.reactionByMe.reactionText === 'string') {
                    const myEmoji = rxRes.reactionByMe.reactionText.trim();
                    if (myEmoji) {
                        if (!emojiMap.has(myEmoji)) {
                            emojiMap.set(myEmoji, { emoji: myEmoji, senders: ['You'], hasReactionByMe: true, count: 1 });
                        } else {
                            const bucket = emojiMap.get(myEmoji);
                            bucket.hasReactionByMe = true;
                            if (!bucket.senders.includes('You')) {
                                bucket.senders.push('You');
                            }
                            bucket.count = Math.max(bucket.count, bucket.senders.length);
                        }
                    }
                }

                for (const entry of emojiMap.values()) {
                    if (entry.emoji && entry.count > 0) {
                        reactionsData.push(entry);
                    }
                }
            }
        } catch (e) {}
    }

    let resolvedTimestamp = null;
    const tsCandidates = [
        msg && msg.t,
        msg && msg.timestamp,
        msg && msg.__x_t,
        msg && msg.attributes && msg.attributes.t,
        msg && msg._data && msg._data.t,
        msg && msg._data && msg._data.timestamp,
        msg && msg.senderTimestampMs ? Math.floor(Number(msg.senderTimestampMs) / 1000) : null,
        msg && msg._data && msg._data.senderTimestampMs ? Math.floor(Number(msg._data.senderTimestampMs) / 1000) : null,
    ];
    for (const rawTs of tsCandidates) {
        const numTs = Number(rawTs);
        if (Number.isFinite(numTs) && numTs > 0) {
            resolvedTimestamp = numTs > 1e11 ? Math.floor(numTs / 1000) : Math.floor(numTs);
            break;
        }
    }

    return {
        id: msgIdStr,
        chatId: chatIdStr,
        chatName: (chat && (chat.name || (chat.id && chat.id.user))) || '',
        timestamp: resolvedTimestamp,
        sender: fromStr,
        author: authorStr,
        senderName: senderName,
        senderNumber: senderNumber,
        content: content,
        caption: extractedCaption,
        fromMe: Boolean(msg.fromMe || msg.id && msg.id.fromMe),
        isGroup: isGroup,
        hasMedia: hasMedia,
        type: msgType,
        location: locationData,
        contacts: contactData,
        poll: pollData,
        reactions: reactionsData
    };
}
`;

async function downloadAndSaveMedia(msgId, msgType) {
    if (!page || !msgId) return null;
    try {
        const base64Data = await page.evaluate(async (id) => {
            const blob = await window.WPP.chat.downloadMedia(id);
            if (!blob) return null;
            return await window.WPP.util.blobToBase64(blob);
        }, msgId);

        if (!base64Data) return null;

        let mimeType = 'application/octet-stream';
        let rawBase64 = base64Data;

        const commaIdx = base64Data.indexOf(',');
        if (base64Data.startsWith('data:') && commaIdx !== -1) {
            const meta = base64Data.slice(5, commaIdx);
            mimeType = meta.split(';')[0].trim() || 'application/octet-stream';
            rawBase64 = base64Data.slice(commaIdx + 1).trim();
        } else {
            const matches = base64Data.match(/^data:([^;,]+)(?:;[^,]*)?;base64,(.+)$/s);
            if (matches) {
                mimeType = matches[1].trim();
                rawBase64 = matches[2].trim();
            }
        }

        const buffer = Buffer.from(rawBase64, 'base64');
        const detected = detectMediaFromBuffer(buffer, mimeType, msgType);

        const safeId = msgId.replace(/[^a-zA-Z0-9_-]/g, '_');
        const filename = `${safeId}.${detected.extension}`;
        const filePath = path.join(uploadDir, filename);

        fs.writeFileSync(filePath, buffer);
        return filePath;
    } catch (e) {
        console.error(`Failed to download media for message ${msgId}:`, e.message);
        return null;
    }
}

// --- Endpoints ---

app.get('/status', (req, res) => {
    res.json({
        ready: isReady,
        qr: currentQR,
        browserAttached: Boolean(browser && page),
        initializing: isInitializing,
        error: lastInitError
    });
});

app.post('/update_engine', async (req, res) => {
    try {
        const success = await injectWaJs();
        res.json({ success });
    } catch (e) {
        res.status(500).json({ error: e.message });
    }
});

app.post('/shutdown', async (req, res) => {
    console.log('Shutdown requested via API');
    res.json({ success: true });
    setTimeout(forceShutdown, 100);
});

app.get('/unread', async (req, res) => {
    if (!isReady || !page) return res.status(503).json({ error: 'Client not ready' });
    try {
        console.log('[DEBUG] /unread endpoint called via WA-JS');
        const unreadData = await page.evaluate(async (resolveHelper, serializeHelper, visibilityHelper) => {
            eval(resolveHelper);
            eval(serializeHelper);
            eval(visibilityHelper);

            const visibleItems = await getVisibleUnreadMessagesInBrowser();
            let unreadList = [];

            for (const item of visibleItems) {
                unreadList.push(await serializeMsgInBrowser(item.msg, item.chat));
            }
            return unreadList;
        }, browserResolveTarget, browserSerializeMessage, browserMessageVisibilityHelper);

        for (const msg of unreadData) {
            if (msg.hasMedia) {
                msg.mediaPath = await downloadAndSaveMedia(msg.id, msg.type);
            }
        }

        res.json({ unread: unreadData });
    } catch (e) {
        console.error('Unread extraction failed via WA-JS:', e);
        res.status(500).json({ error: 'Protocol mismatch: Waiting for WA-JS update.', details: e.message });
    }
});

function sanitizeVisibleUnreadFilterPayload(rawBody) {
    const body = (rawBody && typeof rawBody === 'object') ? rawBody : {};
    const toStringList = (val) => (Array.isArray(val) ? val.filter((v) => v != null && String(v).trim() !== '').map((v) => String(v).trim()) : []);
    return {
        chatIds: toStringList(body.chatIds),
        msgIds: toStringList(body.msgIds),
        stanzaIds: toStringList(body.stanzaIds),
        hasUntracked: Boolean(body.hasUntracked)
    };
}

async function handleVisibleUnreadCount(req, res) {
    if (!isReady || !page) return res.status(503).json({ error: 'Client not ready' });
    const { chatIds, msgIds, stanzaIds, hasUntracked } = sanitizeVisibleUnreadFilterPayload(req && req.body);

    try {
        const counts = await page.evaluate(async (visibilityHelper, filters) => {
            eval(visibilityHelper);
            return await countVisibleUnreadInBrowser(filters);
        }, browserMessageVisibilityHelper, { chatIds, msgIds, stanzaIds, hasUntracked });

        res.json(counts);
    } catch (e) {
        console.error('Visible unread count check failed via WA-JS:', e);
        res.status(500).json({ error: 'Protocol mismatch: Waiting for WA-JS update.', details: e.message });
    }
}

app.post('/unread/visible_count', handleVisibleUnreadCount);
app.get('/unread/visible_count', handleVisibleUnreadCount);

app.post('/mark_read', async (req, res) => {
    if (!isReady || !page) return res.status(503).json({ error: 'Client not ready' });
    const { chatId } = req.body;
    try {
        await page.evaluate(async (cid, resolveHelper) => {
            eval(resolveHelper);
            const effectiveCid = (await resolveExistingChatIdInBrowser(cid)) || cid;
            await window.WPP.chat.markIsRead(effectiveCid);
            if (window.__openAmityUnreadSeen && typeof window.__openAmityUnreadSeen === 'object') {
                if (cid) delete window.__openAmityUnreadSeen[String(cid)];
                if (effectiveCid) delete window.__openAmityUnreadSeen[String(effectiveCid)];
            }
        }, chatId, browserResolveTarget);
        res.json({ success: true });
    } catch (e) {
        res.status(500).json({ error: e.message });
    }
});

app.post('/react', async (req, res) => {
    if (!isReady || !page) return res.status(503).json({ error: 'Client not ready' });
    const { msgId, reaction } = req.body;
    try {
        await page.evaluate(async (mid, rx) => {
            await window.WPP.chat.sendReactionToMessage(mid, rx);
        }, msgId, reaction);
        res.json({ success: true });
    } catch (e) {
        res.status(500).json({ error: e.message });
    }
});

app.get('/resolve', async (req, res) => {
    if (!isReady || !page) return res.status(503).json({ error: 'Client not ready' });
    const target = req.query.target;
    if (!target) return res.status(400).json({ error: 'No target provided' });

    try {
        const chatId = await page.evaluate(async (t, resolveHelper) => {
            eval(resolveHelper);
            return await resolveTargetInBrowser(t);
        }, target, browserResolveTarget);

        if (chatId) {
            res.json({ target: chatId });
        } else {
            res.status(404).json({ error: 'Target not found' });
        }
    } catch (e) {
        res.status(500).json({ error: e.message });
    }
});

app.get('/recent', async (req, res) => {
    if (!isReady || !page) return res.status(503).json({ error: 'Client not ready' });
    const n = parseInt(req.query.n, 10) || 30;
    const target = req.query.target;

    try {
        console.log(`[DEBUG] /recent endpoint called. target=${target} n=${n}`);
        const messagesData = await page.evaluate(async (t, count, resolveHelper, serializeHelper) => {
            eval(resolveHelper);
            eval(serializeHelper);

            let allMsgs = [];
            if (t) {
                const chatId = await resolveTargetInBrowser(t);
                if (!chatId) return { error: `Target not found: ${t}` };
                const existingChatId = await resolveExistingChatIdInBrowser(chatId);
                if (!existingChatId) {
                    return { messages: [] };
                }
                const chat = await window.WPP.chat.get(existingChatId);
                let msgs = [];
                try {
                    msgs = (await window.WPP.chat.getMessages(existingChatId, { count: count })) || [];
                } catch (err) {
                    if (err && /chat not found/i.test(String(err.message || err))) {
                        return { messages: [] };
                    }
                    throw err;
                }
                let lastKnownTs = 0;
                for (let i = 0; i < msgs.length; i++) {
                    const serialized = await serializeMsgInBrowser(msgs[i], chat);
                    if (typeof serialized.timestamp === 'number' && serialized.timestamp > 0) {
                        lastKnownTs = serialized.timestamp;
                    }
                    serialized._sortTs = (typeof serialized.timestamp === 'number' && serialized.timestamp > 0)
                        ? serialized.timestamp
                        : lastKnownTs;
                    serialized._chatIdx = i;
                    allMsgs.push(serialized);
                }
            } else {
                const chats = await window.WPP.chat.list({ count: 15 });
                for (const chat of chats) {
                    let msgs = [];
                    try {
                        msgs = (await window.WPP.chat.getMessages(chat.id, { count: 5 })) || [];
                    } catch (err) {
                        continue;
                    }
                    let lastKnownTs = 0;
                    for (let i = 0; i < msgs.length; i++) {
                        const serialized = await serializeMsgInBrowser(msgs[i], chat);
                        if (typeof serialized.timestamp === 'number' && serialized.timestamp > 0) {
                            lastKnownTs = serialized.timestamp;
                        }
                        serialized._sortTs = (typeof serialized.timestamp === 'number' && serialized.timestamp > 0)
                            ? serialized.timestamp
                            : lastKnownTs;
                        serialized._chatIdx = i;
                        allMsgs.push(serialized);
                    }
                }
            }

            allMsgs.sort((a, b) => (b._sortTs - a._sortTs) || (b._chatIdx - a._chatIdx));
            const trimmed = allMsgs.slice(0, count).map(({ _sortTs, _chatIdx, ...rest }) => rest);
            return { messages: trimmed };
        }, target, n, browserResolveTarget, browserSerializeMessage);

        if (messagesData.error) {
            return res.status(404).json({ error: messagesData.error });
        }

        const msgs = messagesData.messages || [];
        for (const msg of msgs) {
            if (msg.hasMedia) {
                msg.mediaPath = await downloadAndSaveMedia(msg.id, msg.type);
            }
        }

        res.json({ messages: msgs });
    } catch (e) {
        console.error('Recent extraction failed via WA-JS:', e);
        res.status(500).json({ error: 'Recent messages extraction failed via WA-JS.', details: e.message });
    }
});

app.get('/recent/:chatId', async (req, res) => {
    if (!isReady || !page) return res.status(503).json({ error: 'Client not ready' });
    const n = parseInt(req.query.n, 10) || 30;
    const targetChatId = req.params.chatId;

    try {
        const messagesData = await page.evaluate(async (cid, count, resolveHelper, serializeHelper) => {
            eval(resolveHelper);
            eval(serializeHelper);
            const effectiveChatId = await resolveExistingChatIdInBrowser(cid);
            if (!effectiveChatId) return [];
            const chat = await window.WPP.chat.get(effectiveChatId);
            let msgs = [];
            try {
                msgs = (await window.WPP.chat.getMessages(effectiveChatId, { count: count })) || [];
            } catch (err) {
                if (err && /chat not found/i.test(String(err.message || err))) {
                    return [];
                }
                throw err;
            }
            let allMsgs = [];
            let lastKnownTs = 0;
            for (let i = 0; i < msgs.length; i++) {
                const serialized = await serializeMsgInBrowser(msgs[i], chat);
                if (typeof serialized.timestamp === 'number' && serialized.timestamp > 0) {
                    lastKnownTs = serialized.timestamp;
                }
                serialized._sortTs = (typeof serialized.timestamp === 'number' && serialized.timestamp > 0)
                    ? serialized.timestamp
                    : lastKnownTs;
                serialized._chatIdx = i;
                allMsgs.push(serialized);
            }
            allMsgs.sort((a, b) => (b._sortTs - a._sortTs) || (b._chatIdx - a._chatIdx));
            return allMsgs.map(({ _sortTs, _chatIdx, ...rest }) => rest);
        }, targetChatId, n, browserResolveTarget, browserSerializeMessage);

        for (const msg of messagesData) {
            if (msg.hasMedia) {
                msg.mediaPath = await downloadAndSaveMedia(msg.id, msg.type);
            }
        }

        res.json({ messages: messagesData });
    } catch (e) {
        console.error('Recent chatId extraction failed via WA-JS:', e);
        res.status(500).json({ error: 'Recent chat extraction failed via WA-JS.', details: e.message });
    }
});

app.post('/send', upload.single('media'), async (req, res) => {
    if (!isReady || !page) return res.status(503).json({ error: 'Client not ready' });
    const { target, text, reply_to, isVoice } = req.body;

    try {
        const resolvedChatId = await page.evaluate(async (t, resolveHelper) => {
            eval(resolveHelper);
            return await resolveTargetInBrowser(t);
        }, target, browserResolveTarget);

        if (!resolvedChatId) {
            if (req.file) fs.unlinkSync(req.file.path);
            return res.status(404).json({ error: `Could not resolve target: ${target}` });
        }

        let sendOptions = {};
        if (reply_to) {
            sendOptions.quotedMsg = reply_to;
        }

        // Parse mentions
        if (text) {
            const mentionMatches = text.match(/@(\d+)/g);
            if (mentionMatches) {
                sendOptions.mentionedList = mentionMatches.map(m => m.substring(1) + '@c.us');
            }
        }

        if (req.file) {
            const mimeType = req.file.mimetype || 'application/octet-stream';
            const filename = req.file.originalname || 'file';
            const fileDataB64 = fs.readFileSync(req.file.path, { encoding: 'base64' });
            const dataUrl = `data:${mimeType};base64,${fileDataB64}`;
            const isVoiceNote = isVoice === 'true' || isVoice === true;

            await page.evaluate(async (cid, dUrl, isV, txt, fname, opts) => {
                if (isV) {
                    await window.WPP.chat.sendFileMessage(cid, dUrl, {
                        type: 'audio',
                        isPtt: true,
                        ...opts
                    });
                } else {
                    await window.WPP.chat.sendFileMessage(cid, dUrl, {
                        type: 'auto-detect',
                        filename: fname,
                        caption: txt || undefined,
                        ...opts
                    });
                }
            }, resolvedChatId, dataUrl, isVoiceNote, text, filename, sendOptions);

            fs.unlinkSync(req.file.path);
        } else {
            await page.evaluate(async (cid, txt, opts) => {
                await window.WPP.chat.sendTextMessage(cid, txt, opts);
            }, resolvedChatId, text || '', sendOptions);
        }

        res.json({ success: true, target: resolvedChatId });
    } catch (e) {
        if (req.file && fs.existsSync(req.file.path)) {
            fs.unlinkSync(req.file.path);
        }
        res.status(500).json({ error: e.message });
    }
});

app.post('/send_location', async (req, res) => {
    if (!isReady || !page) return res.status(503).json({ error: 'Client not ready' });
    const { target, lat, lng, name, address, url, reply_to } = req.body;

    if (!target) {
        return res.status(400).json({ error: 'Missing required field: target' });
    }
    const parsedLat = typeof lat === 'string' ? parseFloat(lat) : Number(lat);
    const parsedLng = typeof lng === 'string' ? parseFloat(lng) : Number(lng);
    if (isNaN(parsedLat) || isNaN(parsedLng)) {
        return res.status(400).json({ error: 'Invalid or missing coordinates (lat, lng)' });
    }

    try {
        const resolvedChatId = await page.evaluate(async (t, resolveHelper) => {
            eval(resolveHelper);
            return await resolveTargetInBrowser(t);
        }, target, browserResolveTarget);

        if (!resolvedChatId) {
            return res.status(404).json({ error: `Could not resolve target: ${target}` });
        }

        let sendOptions = {};
        if (reply_to) {
            sendOptions.quotedMsg = reply_to;
        }

        const locationOptions = {
            lat: parsedLat,
            lng: parsedLng,
            name: name || undefined,
            address: address || undefined,
            url: url || undefined,
            ...sendOptions
        };

        await page.evaluate(async (cid, opts) => {
            await window.WPP.chat.sendLocationMessage(cid, opts);
        }, resolvedChatId, locationOptions);

        res.json({ success: true, target: resolvedChatId });
    } catch (e) {
        res.status(500).json({ error: e.message });
    }
});

app.post('/send_contact', async (req, res) => {
    if (!isReady || !page) return res.status(503).json({ error: 'Client not ready' });
    const { target, name, phone, organization, email, vcard, contacts, reply_to } = req.body;

    if (!target) {
        return res.status(400).json({ error: 'Missing required field: target' });
    }

    if (!name && !phone && !vcard && (!contacts || (Array.isArray(contacts) && contacts.length === 0))) {
        return res.status(400).json({ error: 'Missing contact information (name, phone, vcard, or contacts)' });
    }

    try {
        const resolvedChatId = await page.evaluate(async (t, resolveHelper) => {
            eval(resolveHelper);
            return await resolveTargetInBrowser(t);
        }, target, browserResolveTarget);

        if (!resolvedChatId) {
            return res.status(404).json({ error: `Could not resolve target: ${target}` });
        }

        let sendOptions = {};
        if (reply_to) {
            sendOptions.quotedMsg = reply_to;
        }

        const contactPayload = {
            name: name || undefined,
            phone: phone || undefined,
            organization: organization || undefined,
            email: email || undefined,
            vcard: vcard || undefined,
            contacts: contacts || undefined
        };

        await page.evaluate(async (cid, data, opts) => {
            function buildVCard(cName, cPhone, cOrg, cEmail) {
                let cleanPhone = (cPhone || '').replace(/[^\d]/g, '');
                let lines = [
                    'BEGIN:VCARD',
                    'VERSION:3.0',
                    'FN:' + (cName || cleanPhone || 'Contact'),
                    'N:' + (cName || cleanPhone || 'Contact') + ';;;;'
                ];
                if (cleanPhone) {
                    lines.push('TEL;type=CELL;type=VOICE;waid=' + cleanPhone + ':+' + cleanPhone);
                }
                if (cOrg) {
                    lines.push('ORG:' + cOrg);
                }
                if (cEmail) {
                    lines.push('EMAIL;type=INTERNET:' + cEmail);
                }
                lines.push('END:VCARD');
                return lines.join('\n');
            }

            // Case 1: Multi-contact array
            if (data.contacts && Array.isArray(data.contacts) && data.contacts.length > 0) {
                const list = [];
                for (const item of data.contacts) {
                    if (item.vcard) {
                        list.push({
                            vcard: item.vcard,
                            displayName: item.name || item.displayName || 'Contact'
                        });
                    } else {
                        const iName = item.name || item.displayName || 'Contact';
                        const iPhone = item.phone || item.id || '';
                        const vcardText = buildVCard(iName, iPhone, item.organization || item.org, item.email);
                        list.push({
                            vcard: vcardText,
                            displayName: iName
                        });
                    }
                }
                if (list.length === 1) {
                    return await window.WPP.chat.sendRawMessage(cid, {
                        type: 'vcard',
                        body: list[0].vcard,
                        vcardFormattedName: list[0].displayName
                    }, opts);
                } else {
                    return await window.WPP.chat.sendRawMessage(cid, {
                        type: 'multi_vcard',
                        vcardList: list
                    }, opts);
                }
            }

            // Case 2: Raw vCard string provided
            if (data.vcard && typeof data.vcard === 'string') {
                let vcardName = data.name;
                if (!vcardName) {
                    const fnMatch = data.vcard.match(/FN(?:;[^:]*)?:([^\r\n]+)/i);
                    vcardName = fnMatch ? fnMatch[1].trim() : 'Contact';
                }
                return await window.WPP.chat.sendRawMessage(cid, {
                    type: 'vcard',
                    body: data.vcard,
                    vcardFormattedName: vcardName
                }, opts);
            }

            // Case 3: Single contact (with name, phone, optional org/email)
            let resolvedPhone = data.phone;
            let resolvedName = data.name;

            // If phone is missing, try looking up contact by name
            if (!resolvedPhone && resolvedName) {
                try {
                    const contactsList = await window.WPP.contact.list();
                    const lower = resolvedName.toLowerCase();
                    const matched = contactsList.find(c => (c.name && c.name.toLowerCase() === lower) || (c.pushname && c.pushname.toLowerCase() === lower));
                    if (matched) {
                        resolvedPhone = (matched.id && (matched.id._serialized || matched.id)) || '';
                        resolvedName = resolvedName || matched.name || matched.pushname;
                    }
                } catch (e) {}
            }

            if (!resolvedPhone && !resolvedName) {
                throw new Error('Could not resolve contact details to send');
            }

            // If organization or email is present, send rich custom vCard
            if (data.organization || data.email) {
                const vcardText = buildVCard(resolvedName, resolvedPhone, data.organization, data.email);
                return await window.WPP.chat.sendRawMessage(cid, {
                    type: 'vcard',
                    body: vcardText,
                    vcardFormattedName: resolvedName || 'Contact'
                }, opts);
            }

            // Standard contact card via WPP.chat.sendVCardContactMessage
            let wid = resolvedPhone;
            if (wid && !wid.includes('@')) {
                const cleanDigits = wid.replace(/[^\d]/g, '');
                wid = cleanDigits + '@c.us';
            }
            if (!wid) {
                const vcardText = buildVCard(resolvedName, '', '', '');
                return await window.WPP.chat.sendRawMessage(cid, {
                    type: 'vcard',
                    body: vcardText,
                    vcardFormattedName: resolvedName || 'Contact'
                }, opts);
            }

            return await window.WPP.chat.sendVCardContactMessage(cid, {
                id: wid,
                name: resolvedName || wid.split('@')[0]
            }, opts);
        }, resolvedChatId, contactPayload, sendOptions);

        res.json({ success: true, target: resolvedChatId });
    } catch (e) {
        res.status(500).json({ error: e.message });
    }
});

app.post('/vote_poll', async (req, res) => {
    if (!isReady || !page) return res.status(503).json({ error: 'Client not ready' });
    const { msgId, options } = req.body;

    if (!msgId) {
        return res.status(400).json({ error: 'Missing required field: msgId' });
    }
    if (options === undefined || options === null) {
        return res.status(400).json({ error: 'Missing required field: options' });
    }

    try {
        const result = await page.evaluate(async (id, rawOptions) => {
            let msg = null;
            try {
                msg = await window.WPP.chat.getMessageById(id);
            } catch (e) {}

            if (!msg && window.WPP.loader && window.WPP.loader.loadModule) {
                try {
                    const mc = window.WPP.loader.loadModule('WAWebMsgCollection');
                    if (mc && mc.MsgCollection) {
                        msg = mc.MsgCollection.get(id);
                        if (!msg && typeof mc.MsgCollection.getModelsArray === 'function') {
                            msg = mc.MsgCollection.getModelsArray().find(m => {
                                const mid = (m.id && (m.id._serialized || m.id)) || '';
                                const stanza = (m.id && m.id.id) || '';
                                return mid === id || stanza === id;
                            }) || null;
                        }
                    }
                } catch (e) {}
            }

            if (!msg) {
                return { error: `Poll message not found: ${id}` };
            }

            const rawPollOptions = Array.isArray(msg.pollOptions)
                ? msg.pollOptions
                : (msg.pollOptions && typeof msg.pollOptions.toArray === 'function' ? msg.pollOptions.toArray() : []);

            const isPollMsg = msg.type === 'poll_creation' || Boolean(msg.pollName && rawPollOptions.length > 0);
            if (!isPollMsg) {
                return { error: `Message ${id} is not a poll` };
            }

            if (msg.pollInvalidated) {
                return { error: 'This poll is no longer valid' };
            }

            const pollOptions = rawPollOptions.map((opt, idx) => ({
                localId: (opt && typeof opt.localId === 'number') ? opt.localId : idx,
                name: (opt && opt.name != null) ? String(opt.name) : ('Option ' + idx)
            }));

            function matchSingleOption(val) {
                if (typeof val === 'number' && Number.isInteger(val)) {
                    return pollOptions.find(o => o.localId === val) || pollOptions[val] || null;
                }
                if (typeof val === 'string') {
                    const s = val.trim();
                    if (!s) return null;

                    // 1. Exact option name match (case-sensitive then case-insensitive)
                    let m = pollOptions.find(o => o.name === s) || pollOptions.find(o => o.name.trim().toLowerCase() === s.toLowerCase());
                    if (m) return m;

                    // 2. Pure integer string (e.g. "0", "1")
                    if (/^\d+$/.test(s)) {
                        const num = parseInt(s, 10);
                        m = pollOptions.find(o => o.localId === num) || pollOptions[num];
                        if (m) return m;
                    }

                    // 3. Formatted "[0] Option Name" or "[0]"
                    const bracketMatch = s.match(/^\[(\d+)\](?:\s*(.*))?$/);
                    if (bracketMatch) {
                        const num = parseInt(bracketMatch[1], 10);
                        m = pollOptions.find(o => o.localId === num) || pollOptions[num];
                        if (m) return m;
                    }

                    // 4. Unquoted option name match
                    const unquoted = s.replace(/^["']|["']$/g, '').trim();
                    if (unquoted && unquoted !== s) {
                        m = pollOptions.find(o => o.name === unquoted) || pollOptions.find(o => o.name.trim().toLowerCase() === unquoted.toLowerCase());
                        if (m) return m;
                    }

                    // 5. Unambiguous case-insensitive substring match
                    if (unquoted) {
                        const partialMatches = pollOptions.filter(o => o.name.toLowerCase().includes(unquoted.toLowerCase()));
                        if (partialMatches.length === 1) return partialMatches[0];
                    }
                }
                return null;
            }

            const inputList = Array.isArray(rawOptions) ? rawOptions : [rawOptions];
            const selectedLocalIds = [];
            const selectedOptionsDetails = [];

            for (const item of inputList) {
                if (item === null || item === undefined || item === '') continue;
                let matched = matchSingleOption(item);
                if (matched) {
                    if (!selectedLocalIds.includes(matched.localId)) {
                        selectedLocalIds.push(matched.localId);
                        selectedOptionsDetails.push({ localId: matched.localId, name: matched.name });
                    }
                    continue;
                }

                // If a single string did not match any option directly and contains commas, try splitting on commas
                if (typeof item === 'string' && item.includes(',')) {
                    const subParts = item.split(',').map(p => p.trim()).filter(Boolean);
                    let allSubMatched = subParts.length > 0;
                    const tempMatched = [];
                    for (const sp of subParts) {
                        const sm = matchSingleOption(sp);
                        if (!sm) {
                            allSubMatched = false;
                            break;
                        }
                        tempMatched.push(sm);
                    }
                    if (allSubMatched) {
                        for (const sm of tempMatched) {
                            if (!selectedLocalIds.includes(sm.localId)) {
                                selectedLocalIds.push(sm.localId);
                                selectedOptionsDetails.push({ localId: sm.localId, name: sm.name });
                            }
                        }
                        continue;
                    }
                }

                const availableDesc = pollOptions.map(o => `[${o.localId}] "${o.name}"`).join(', ');
                return { error: `Invalid poll option: "${item}". Available options: ${availableDesc}` };
            }

            const selectableCount = typeof msg.pollSelectableOptionsCount === 'number' ? msg.pollSelectableOptionsCount : 0;
            if (selectableCount === 1 && selectedLocalIds.length > 1) {
                return { error: `This is a single-choice poll (max 1 option), but ${selectedLocalIds.length} options were provided.` };
            }
            if (selectableCount > 1 && selectedLocalIds.length > selectableCount) {
                return { error: `This poll allows selecting at most ${selectableCount} options, but ${selectedLocalIds.length} options were provided.` };
            }

            // Hydrate existing poll vote addons so previous vote state is synchronized
            try {
                const h = window.WPP.loader && window.WPP.loader.loadModule && window.WPP.loader.loadModule('WAWebAddonHydrationUtils');
                const mt = window.WPP.loader && window.WPP.loader.loadModule && window.WPP.loader.loadModule('WAWebMsgType');
                if (h && typeof h.hydrateAddons === 'function' && msg.id) {
                    await h.hydrateAddons({
                        ids: [msg.id],
                        hydrationType: (mt && mt.MSG_TYPE && mt.MSG_TYPE.POLL_UPDATE) || 'poll_update'
                    });
                }
            } catch (e) {}

            if (window.WPP.loader && typeof window.WPP.loader.ensureLazyModule === 'function') {
                try {
                    await window.WPP.loader.ensureLazyModule('WAWebPollsSendVoteMsgAction');
                } catch (e) {}
            }

            let sendVoteMod = window.WPP.loader && window.WPP.loader.loadModule
                ? window.WPP.loader.loadModule('WAWebPollsSendVoteMsgAction')
                : null;
            if (!sendVoteMod || typeof sendVoteMod.sendVote !== 'function') {
                if (window.WPP.loader && typeof window.WPP.loader.search === 'function') {
                    sendVoteMod = window.WPP.loader.search(
                        m => m && typeof m.sendVote === 'function' && typeof m.resendVote === 'function',
                        false,
                        /PollsSendVote/
                    );
                }
            }

            if (!sendVoteMod || typeof sendVoteMod.sendVote !== 'function') {
                return { error: 'WhatsApp poll voting module (WAWebPollsSendVoteMsgAction) is not available' };
            }

            const safeMsg = typeof msg.safe === 'function' ? msg.safe() : { id: msg.id, unsafe: () => msg };
            const selectedSet = new Set(selectedLocalIds);
            await sendVoteMod.sendVote(safeMsg, selectedSet);

            return {
                success: true,
                msgId: (msg.id && (msg.id._serialized || msg.id)) || id,
                question: msg.pollName || '',
                selectedOptions: selectedOptionsDetails
            };
        }, msgId, options);

        if (result && result.error) {
            return res.status(400).json({ error: result.error });
        }
        res.json(result || { success: true });
    } catch (e) {
        res.status(500).json({ error: e.message });
    }
});


function parseBase64DataUrl(base64Data) {
    const input = typeof base64Data === 'string' ? base64Data : '';
    let mimeType = 'application/octet-stream';
    let rawBase64 = input;

    const commaIdx = input.indexOf(',');
    if (input.startsWith('data:') && commaIdx !== -1) {
        const meta = input.slice(5, commaIdx);
        mimeType = meta.split(';')[0].trim() || 'application/octet-stream';
        rawBase64 = input.slice(commaIdx + 1).trim();
    } else {
        const matches = input.match(/^data:([^;,]+)(?:;[^,]*)?;base64,(.+)$/s);
        if (matches) {
            mimeType = matches[1].trim();
            rawBase64 = matches[2].trim();
        }
    }
    return { mimeType, rawBase64 };
}

app.get('/media/:msgId', async (req, res) => {
    if (!isReady || !page) return res.status(503).json({ error: 'Client not ready' });
    try {
        const base64Data = await page.evaluate(async (id) => {
            const blob = await window.WPP.chat.downloadMedia(id);
            if (!blob) return null;
            return await window.WPP.util.blobToBase64(blob);
        }, req.params.msgId);

        if (!base64Data) {
            return res.status(404).json({ error: 'No media found or download failed' });
        }

        const { mimeType, rawBase64 } = parseBase64DataUrl(base64Data);
        const buffer = Buffer.from(rawBase64, 'base64');
        const detected = detectMediaFromBuffer(buffer, mimeType, '');

        res.set('Content-Type', detected.mimeType);
        res.send(buffer);
    } catch (e) {
        res.status(500).json({ error: e.message });
    }
});

if (require.main === module) {
    server = app.listen(port, '127.0.0.1', () => {
        console.log(`WhatsApp WA-JS Bridge running on 127.0.0.1:${port}`);
    });

    process.on('SIGTERM', () => {
        console.log('SIGTERM signal received');
        forceShutdown();
    });
}

module.exports = {
    app,
    isAllowedLoopbackHost,
    isAllowedLoopbackOrigin,
    verifyBearerToken,
    createAuthMiddleware,
    canUseChromiumSandbox,
    browserMentionHelper,
    browserMessageVisibilityHelper,
    browserResolveTarget,
    browserSerializeMessage,
    sanitizeVisibleUnreadFilterPayload,
    parseBase64DataUrl,
    detectMediaFromBuffer
};
