'use strict';

const MAX_ISOBMFF_BOXES = 256;
const MAX_MOOV_BYTES = 16 * 1024 * 1024;

const AUDIO_ONLY_ISOBMFF_BRANDS = new Set(['M4A ', 'M4B ', 'M4P ', 'F4A ', 'F4B ']);
const AVIF_BRANDS = new Set(['avif', 'avis']);
const HEIC_BRANDS = new Set(['heic', 'heix', 'hevc', 'hevx', 'mif1', 'msf1']);
const BMP_DIB_SIZES = new Set([12, 40, 52, 56, 108, 124]);

const MIME_ALIASES = {
    'audio/x-m4a': 'audio/mp4',
    'audio/m4a': 'audio/mp4',
    'audio/mp3': 'audio/mpeg',
    'audio/x-wav': 'audio/wav',
    'audio/wave': 'audio/wav',
    'audio/x-flac': 'audio/flac',
    'audio/x-aac': 'audio/aac',
    'image/x-ms-bmp': 'image/bmp',
};

const MIME_TO_EXTENSION = {
    'audio/mp4': 'm4a',
    'audio/mpeg': 'mp3',
    'audio/ogg': 'ogg',
    'audio/opus': 'opus',
    'audio/wav': 'wav',
    'audio/flac': 'flac',
    'audio/aac': 'aac',
    'audio/amr': 'amr',
    'audio/amr-wb': 'amr',
    'audio/aiff': 'aiff',
    'audio/webm': 'webm',
    'audio/x-matroska': 'mka',
    'video/mp4': 'mp4',
    'video/quicktime': 'mov',
    'video/3gpp': '3gp',
    'video/webm': 'webm',
    'video/ogg': 'ogv',
    'video/x-msvideo': 'avi',
    'video/x-matroska': 'mkv',
    'image/jpeg': 'jpg',
    'image/png': 'png',
    'image/gif': 'gif',
    'image/webp': 'webp',
    'image/bmp': 'bmp',
    'image/tiff': 'tiff',
    'image/avif': 'avif',
    'image/heic': 'heic',
    'application/pdf': 'pdf',
};

function normalizeMime(mimeType) {
    if (!mimeType || typeof mimeType !== 'string') return '';
    const cleaned = mimeType.split(';', 1)[0].trim().toLowerCase();
    if (!cleaned) return '';
    return MIME_ALIASES[cleaned] || cleaned;
}

function scanMoovForHandlers(buffer, start, end, depth = 0) {
    if (depth > 6) return { hasVideo: false, hasAudio: false };
    let hasVideo = false;
    let hasAudio = false;
    let pos = start;
    let boxesSeen = 0;

    while (pos + 8 <= end && boxesSeen < MAX_ISOBMFF_BOXES) {
        boxesSeen += 1;
        const size32 = buffer.readUInt32BE(pos);
        const boxType = buffer.toString('ascii', pos + 4, pos + 8);
        let headerSize = 8;
        let boxSize = size32;

        if (size32 === 1) {
            if (pos + 16 > end) break;
            const hi = buffer.readUInt32BE(pos + 8);
            const lo = buffer.readUInt32BE(pos + 12);
            boxSize = hi * 4294967296 + lo;
            headerSize = 16;
        } else if (size32 === 0) {
            boxSize = end - pos;
        }

        if (boxSize < headerSize || pos + boxSize > end) break;

        const payloadStart = pos + headerSize;
        const boxEnd = pos + boxSize;

        if (boxType === 'hdlr') {
            if (payloadStart + 12 <= boxEnd) {
                const handler = buffer.toString('ascii', payloadStart + 8, payloadStart + 12);
                if (handler === 'vide') hasVideo = true;
                else if (handler === 'soun') hasAudio = true;
            }
        } else if (boxType === 'trak' || boxType === 'mdia') {
            const sub = scanMoovForHandlers(buffer, payloadStart, boxEnd, depth + 1);
            hasVideo = hasVideo || sub.hasVideo;
            hasAudio = hasAudio || sub.hasAudio;
        }

        pos = boxEnd;
    }

    return { hasVideo, hasAudio };
}

function inspectIsoBmffTracks(buffer) {
    let pos = 0;
    let boxesSeen = 0;
    const len = buffer.length;

    while (pos + 8 <= len && boxesSeen < MAX_ISOBMFF_BOXES) {
        boxesSeen += 1;
        const size32 = buffer.readUInt32BE(pos);
        const boxType = buffer.toString('ascii', pos + 4, pos + 8);
        let headerSize = 8;
        let boxSize = size32;

        if (size32 === 1) {
            if (pos + 16 > len) break;
            const hi = buffer.readUInt32BE(pos + 8);
            const lo = buffer.readUInt32BE(pos + 12);
            boxSize = hi * 4294967296 + lo;
            headerSize = 16;
        } else if (size32 === 0) {
            boxSize = len - pos;
        }

        if (boxSize < headerSize || pos + boxSize > len) break;

        if (boxType === 'moov') {
            const payloadSize = boxSize - headerSize;
            if (payloadSize <= 0 || payloadSize > MAX_MOOV_BYTES) {
                return { hasVideo: false, hasAudio: false };
            }
            return scanMoovForHandlers(buffer, pos + headerSize, pos + boxSize, 0);
        }

        pos += boxSize;
    }

    return { hasVideo: false, hasAudio: false };
}

function looksLikeAdtsAac(buffer) {
    if (buffer.length < 7) return false;
    const b0 = buffer[0];
    const b1 = buffer[1];
    const b2 = buffer[2];
    const b3 = buffer[3];
    const b4 = buffer[4];
    const b5 = buffer[5];
    if (b0 !== 0xff || (b1 & 0xf6) !== 0xf0) return false;
    const freqIdx = (b2 >> 2) & 0x0f;
    if (freqIdx >= 13) return false;
    const frameLen = ((b3 & 0x03) << 11) | (b4 << 3) | ((b5 >> 5) & 0x07);
    if (frameLen < 7) return false;
    if (buffer.length >= frameLen + 2) {
        const nb0 = buffer[frameLen];
        const nb1 = buffer[frameLen + 1];
        if (nb0 !== 0xff || (nb1 & 0xf6) !== 0xf0) return false;
    }
    return true;
}

function looksLikeMpegAudio(buffer) {
    if (buffer.length < 4) return false;
    const b0 = buffer[0];
    const b1 = buffer[1];
    const b2 = buffer[2];
    const b3 = buffer[3];
    if (b0 !== 0xff || (b1 & 0xe0) !== 0xe0) return false;
    if (b0 === 0xff && b1 === 0xfe && b3 === 0x00) return false;
    const version = (b1 >> 3) & 0x03;
    const layer = (b1 >> 1) & 0x03;
    const bitrateIdx = (b2 >> 4) & 0x0f;
    const srateIdx = (b2 >> 2) & 0x03;
    if (version === 1 || layer === 0 || bitrateIdx === 0 || bitrateIdx === 15 || srateIdx === 3) {
        return false;
    }
    if (layer === 3) return false;
    return true;
}

function detectMimeFromBuffer(buffer, declaredMime) {
    if (!Buffer.isBuffer(buffer) || buffer.length === 0) return '';
    const head = buffer.subarray(0, Math.min(buffer.length, 4096));

    if (head.subarray(0, 5).equals(Buffer.from('%PDF-'))) return 'application/pdf';
    if (head.length >= 3 && head[0] === 0xff && head[1] === 0xd8 && head[2] === 0xff) return 'image/jpeg';
    if (head.length >= 8 && head.subarray(0, 8).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]))) {
        return 'image/png';
    }
    if (head.length >= 6) {
        const gifHdr = head.toString('ascii', 0, 6);
        if (gifHdr === 'GIF87a' || gifHdr === 'GIF89a') return 'image/gif';
    }

    if (head.length >= 12 && head.toString('ascii', 0, 4) === 'RIFF') {
        const riffType = head.toString('ascii', 8, 12);
        if (riffType === 'WEBP') return 'image/webp';
        if (riffType === 'WAVE') return 'audio/wav';
        if (riffType === 'AVI ') return 'video/x-msvideo';
    }

    if (head.length >= 4 && ((head[0] === 0x49 && head[1] === 0x49 && head[2] === 0x2a && head[3] === 0x00) ||
        (head[0] === 0x4d && head[1] === 0x4d && head[2] === 0x00 && head[3] === 0x2a))) {
        return 'image/tiff';
    }

    if (head.length >= 18 && head[0] === 0x42 && head[1] === 0x4d && head.readUInt32LE(6) === 0) {
        const pixelOffset = head.readUInt32LE(10);
        const dibSize = head.readUInt32LE(14);
        if (pixelOffset >= 14 && pixelOffset <= buffer.length && BMP_DIB_SIZES.has(dibSize)) {
            return 'image/bmp';
        }
    }

    if (head.length >= 4 && head.toString('ascii', 0, 4) === 'fLaC') return 'audio/flac';
    if (head.length >= 12 && head.toString('ascii', 0, 4) === 'FORM') {
        const formType = head.toString('ascii', 8, 12);
        if (formType === 'AIFF' || formType === 'AIFC') return 'audio/aiff';
    }
    if (head.length >= 9 && head.toString('ascii', 0, 9) === '#!AMR-WB\n') return 'audio/amr-wb';
    if (head.length >= 6 && head.toString('ascii', 0, 6) === '#!AMR\n') return 'audio/amr';

    if (head.length >= 4 && head.toString('ascii', 0, 4) === 'OggS') {
        if (head.includes(Buffer.from('\x80theora', 'latin1'))) return 'video/ogg';
        return 'audio/ogg';
    }

    if (head.length >= 12 && head.toString('ascii', 4, 8) === 'ftyp') {
        const majorBrand = head.toString('ascii', 8, 12);
        if (AVIF_BRANDS.has(majorBrand)) return 'image/avif';
        if (HEIC_BRANDS.has(majorBrand)) return 'image/heic';
        if (AUDIO_ONLY_ISOBMFF_BRANDS.has(majorBrand)) return 'audio/mp4';

        const { hasVideo, hasAudio } = inspectIsoBmffTracks(buffer);
        if (hasVideo) {
            if (majorBrand === 'qt  ') return 'video/quicktime';
            if (majorBrand.startsWith('3gp') || majorBrand.startsWith('3g2')) return 'video/3gpp';
            return 'video/mp4';
        }
        if (hasAudio) {
            if (majorBrand.startsWith('3gp') || majorBrand.startsWith('3g2')) return 'audio/3gpp';
            return 'audio/mp4';
        }

        if (majorBrand === 'qt  ') return 'video/quicktime';
        if (majorBrand.startsWith('3gp') || majorBrand.startsWith('3g2')) return 'video/3gpp';
        const normDeclared = normalizeMime(declaredMime);
        if (normDeclared && normDeclared !== 'application/octet-stream') return normDeclared;
        return 'video/mp4';
    }

    if (head.length >= 4 && head[0] === 0x1a && head[1] === 0x45 && head[2] === 0xdf && head[3] === 0xa3) {
        const isWebm = head.subarray(0, Math.min(head.length, 64)).toString('latin1').toLowerCase().includes('webm');
        const normDeclared = normalizeMime(declaredMime);
        if (normDeclared === 'audio/webm' || normDeclared === 'video/webm' ||
            normDeclared === 'audio/x-matroska' || normDeclared === 'video/x-matroska') {
            return normDeclared;
        }
        return isWebm ? 'video/webm' : 'video/x-matroska';
    }

    if (head.length >= 3 && head.toString('ascii', 0, 3) === 'ID3') return 'audio/mpeg';
    if (looksLikeAdtsAac(head)) return 'audio/aac';
    if (looksLikeMpegAudio(head)) return 'audio/mpeg';

    return '';
}

function detectMediaFromBuffer(buffer, declaredMime = '', msgType = '') {
    const normDeclared = normalizeMime(declaredMime);
    const magicMime = detectMimeFromBuffer(buffer, normDeclared);

    let mimeType = magicMime;
    if (!mimeType) {
        if (normDeclared && normDeclared !== 'application/octet-stream') {
            mimeType = normDeclared;
        } else if (msgType === 'ptt' || msgType === 'audio') {
            mimeType = 'audio/ogg';
        } else {
            mimeType = 'application/octet-stream';
        }
    }

    let extension = MIME_TO_EXTENSION[mimeType];
    if (!extension) {
        if (mimeType.includes('/')) {
            const sub = mimeType.split('/', 2)[1].split('+', 1)[0].trim();
            if (/^[a-z0-9]{1,8}$/i.test(sub) && sub !== 'octet-stream') {
                extension = sub.toLowerCase();
            }
        }
        if (!extension) {
            extension = (msgType === 'ptt' || msgType === 'audio' || mimeType.startsWith('audio/')) ? 'ogg' : 'bin';
        }
    }

    return { mimeType, extension };
}

module.exports = {
    detectMediaFromBuffer,
    detectMimeFromBuffer,
    normalizeMime,
};
