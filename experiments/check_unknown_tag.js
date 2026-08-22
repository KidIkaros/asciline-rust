#!/usr/bin/env node
/**
 * check_unknown_tag.js — pin the forward-compat contract of the SHIPPED
 * browser decoders (web/codec.js): tags they do not implement must produce a
 * loud, nameable Error — never a silent fallback (repeat-last-frame /
 * integer-motion garble). Mirrors the Rust decoder's whitelist guard.
 *
 * Usage:   node experiments/check_unknown_tag.js
 * Exit 0 = contract holds. Any silent fallback or wrong error = exit 1.
 */
'use strict';

const path = require('path');
const zlib = require('zlib');

const codec = require(path.join(__dirname, '..', 'web', 'codec.js'));

let failures = 0;
let passes = 0;

// Wire message: [4B index BE][1B tag][zlib payload]
function msg(index, tag, payload) {
  const head = Buffer.alloc(5);
  head.writeUInt32BE(index >>> 0, 0);
  head[4] = tag;
  return Buffer.concat([head, zlib.deflateSync(Buffer.from(payload))]);
}

async function expectThrow(name, p, pattern) {
  try {
    await p;
    failures++;
    console.error('FAIL ' + name + ': resolved instead of throwing');
  } catch (e) {
    if (!pattern.test(e.message)) {
      failures++;
      console.error('FAIL ' + name + ': wrong error kind: ' + e.message);
    } else {
      passes++;
      console.log('OK  ' + name);
    }
  }
}

async function check(name, fn) {
  try {
    await fn();
    passes++;
    console.log('OK  ' + name);
  } catch (e) {
    failures++;
    console.error('FAIL ' + name + ': ' + e.message);
  }
}

async function main() {
  // ── adaptive decoder ──

  await check('adaptive: RAW tag decodes (sanity)', async () => {
    const cell = 4;
    const dec = codec.makeDecoder(cell);
    const frame = Buffer.alloc(2 * 2 * cell, 7); // cols*rows*cellBytes
    const r = await dec.decode(msg(0, codec.TAG_RAW, frame));
    if (!r || !r.frame) throw new Error('RAW did not decode');
  });

  await check('adaptive: unknown tag throws even with a previous frame', async () => {
    const cell = 4;
    const dec = codec.makeDecoder(cell);
    await dec.decode(msg(0, codec.TAG_RAW, Buffer.alloc(2 * 2 * cell, 7)));
    // Pre-fix this returned the previous frame ("graceful repeat").
    await expectThrow(
      '  -> rejection',
      dec.decode(msg(1, 200, 'junk')),
      /Unknown ASCILINE codec tag/
    );
  });

  await check('adaptive: unknown tag throws without any previous frame', async () => {
    const dec = codec.makeDecoder(4);
    await expectThrow('  -> rejection', dec.decode(msg(0, 9, 'junk')), /Unknown ASCILINE codec tag/);
  });

  // ── profile decoder ──

  await check('profile: unknown tag 9 rejected before parsing', async () => {
    const dec = codec.makeProfileDecoder();
    await expectThrow(
      '  -> rejection',
      dec.decode(msg(0, codec.TAG_PROFILE_CAQ + 1, 'junk')),
      /Unsupported ASCILINE profile codec tag/
    );
  });

  await check('profile: tag 8 passes the whitelist guard', async () => {
    // Deep decode needs a real chroma payload — here we only pin the
    // forward-compat contract: tag 8 must NOT hit the unsupported-tag bail.
    const dec = codec.makeProfileDecoder();
    let threwUnsupported = false;
    try {
      await dec.decode(msg(0, codec.TAG_PROFILE_CAQ, Buffer.alloc(4)));
    } catch (e) {
      threwUnsupported = /Unsupported ASCILINE profile codec tag/.test(e.message);
    }
    if (threwUnsupported) throw new Error('tag 8 wrongly rejected by whitelist');
  });

  await check('profile: adaptive tags routed here are rejected', async () => {
    const dec = codec.makeProfileDecoder();
    for (const tag of [codec.TAG_RAW, codec.TAG_ZLIB, codec.TAG_DELTA, codec.TAG_RLE_FULL]) {
      await expectThrow(
        '  -> rejection (tag ' + tag + ')',
        dec.decode(msg(42, tag, 'x')),
        /Unsupported ASCILINE profile codec tag/
      );
    }
  });

  if (failures > 0) {
    console.error(failures + ' failure(s)');
    process.exit(1);
  }
  console.log('unknown-tag forward-compat contract holds (' + passes + ' checks)');
}

main().catch((e) => {
  console.error('FATAL: ' + e.message);
  process.exit(1);
});
