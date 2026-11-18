// 10.5 WebGPU のホスト側。ブラウザでも Deno（deno run --unstable-webgpu）でも動く。
// 第9.6節の 5 ステップをそのまま書いたもの。

// 各カーネルの workgroup が担当する C のブロックの大きさ
export const KERNELS = {
    naive:   { file: "naive.wgsl",   block: 16 },
    tiled:   { file: "tiled.wgsl",   block: 16 },
    regtile: { file: "regtile.wgsl", block: 64 },
    regtile_unroll: { file: "regtile_unroll.wgsl", block: 64 },   // 10.5 の実験
};

// ANCHOR: device
// 1. デバイスを取得する。timestamp-query があれば GPU 側の時計で測る
export async function createContext() {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new Error("WebGPU is not available");
    const hasTimestamp = adapter.features.has("timestamp-query");
    const device = await adapter.requestDevice({
        requiredFeatures: hasTimestamp ? ["timestamp-query"] : [],
    });
    return { adapter, device, hasTimestamp };
}
// ANCHOR_END: device

export async function loadShader(name) {
    const res = await fetch(new URL(name, import.meta.url));
    return await res.text();
}

// C = A · B を走らせる。A は l × m、B は m × n（row-major の Float32Array）。
// reps 回 dispatch し、1 回あたりの秒数と結果を返す。
// GPU 側の時計が使えず、minSec が正のときは、ホスト側の時計で minSec 秒以上かかるまで投入を繰り返す
export async function runMatmul(ctx, code, block, l, m, n, A, B, reps = 1, minSec = 0) {
    const { device } = ctx;
    // ANCHOR: buffers
    // 2. バッファを確保してデータを書き込む
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    const bufA = device.createBuffer({ size: A.byteLength, usage });
    const bufB = device.createBuffer({ size: B.byteLength, usage });
    const bufC = device.createBuffer({
        size: l * n * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const bufDims = device.createBuffer({
        size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(bufA, 0, A);
    device.queue.writeBuffer(bufB, 0, B);
    device.queue.writeBuffer(bufDims, 0, new Uint32Array([l, m, n, 0]));
    // 読み戻し用。MAP_READ は STORAGE と同時に付けられないので、別のバッファにコピーする
    const readback = device.createBuffer({
        size: l * n * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    // ANCHOR_END: buffers

    // ANCHOR: pipeline
    // 3. シェーダをコンパイルし、パイプラインを作る
    const module = device.createShaderModule({ code });
    const pipeline = device.createComputePipeline({
        layout: "auto", compute: { module, entryPoint: "main" } });
    const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [bufA, bufB, bufC, bufDims].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    // ANCHOR_END: pipeline

    let querySet = null, queryBuf = null, queryRead = null;
    if (ctx.hasTimestamp) {
        querySet = device.createQuerySet({ type: "timestamp", count: 2 });
        queryBuf = device.createBuffer({
            size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
        queryRead = device.createBuffer({
            size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    }

    // ANCHOR: dispatch
    // 4. バインドして dispatch する。workgroup 1 つが C の block × block を担当する
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass(querySet ? {
        timestampWrites: { querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 },
    } : {});
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    for (let r = 0; r < reps; r++) {
        pass.dispatchWorkgroups(Math.ceil(n / block), Math.ceil(l / block));
    }
    pass.end();
    encoder.copyBufferToBuffer(bufC, 0, readback, 0, l * n * 4);
    if (querySet) {
        encoder.resolveQuerySet(querySet, 0, 2, queryBuf, 0);
        encoder.copyBufferToBuffer(queryBuf, 0, queryRead, 0, 16);
    }
    const t0 = performance.now();
    device.queue.submit([encoder.finish()]);

    // 5. 完了を待ち、結果を読み戻す
    await device.queue.onSubmittedWorkDone();
    const hostSec = (performance.now() - t0) * 1e-3;
    await readback.mapAsync(GPUMapMode.READ);
    const C = new Float32Array(readback.getMappedRange().slice(0));
    readback.unmap();
    // ANCHOR_END: dispatch

    let sec = hostSec / reps, gpuSec = null;
    if (queryRead) {
        await queryRead.mapAsync(GPUMapMode.READ);
        const ts = new BigUint64Array(queryRead.getMappedRange().slice(0));
        queryRead.unmap();
        gpuSec = Number(ts[1] - ts[0]) * 1e-9 / reps;   // ナノ秒単位
        // GPU 側の時刻が当てにならない実装がある（macOS の Firefox では、小さい n で
        // 開始と終了が同じ値になった）。ホスト側の時計より大幅に短ければ、ホスト側を使う。
        // ホスト側の時計は起動の時間を含むので少し長めに出るが、桁が違うことはない
        if (gpuSec >= 0.5 * sec) sec = gpuSec;
    }
    // ホスト側の時計で測るときは、全体が十分に長くなるまで投入の回数を倍々に増やす。
    // macOS の Firefox では、完了の通知がおよそ 100 ms 刻みでしか届かなかった
    let hostRepeated = false;
    if (sec !== gpuSec && minSec > 0) {
        for (let k = 1; ; k *= 2) {
            const h0 = performance.now();
            for (let i = 0; i < k; i++) {
                const enc = device.createCommandEncoder();
                const p = enc.beginComputePass();
                p.setPipeline(pipeline);
                p.setBindGroup(0, bindGroup);
                for (let r = 0; r < reps; r++) p.dispatchWorkgroups(Math.ceil(n / block), Math.ceil(l / block));
                p.end();
                device.queue.submit([enc.finish()]);
            }
            await device.queue.onSubmittedWorkDone();
            const h = (performance.now() - h0) * 1e-3;
            if (h >= minSec) { sec = h / (k * reps); hostRepeated = true; break; }
        }
    }
    for (const buf of [bufA, bufB, bufC, bufDims, readback, queryBuf, queryRead]) buf?.destroy();
    querySet?.destroy();
    return { C, sec, gpuSec, hostRepeated };
}

// ---- 検証と計測（第5.2.1節と同じ方針）----

function lcg(seed) {
    let s = seed >>> 0;
    return () => (s = (Math.imul(s, 1664525) + 1013904223) >>> 0);
}

// [-8, 7] の整数。f32 で正確に計算できるので、結果の完全一致を要求できる
export function fillSmallInt(count, seed) {
    const next = lcg(seed), p = new Float32Array(count);
    for (let i = 0; i < count; i++) p[i] = (next() >>> 28) - 8;
    return p;
}

export function fillRandom(count, seed) {
    const next = lcg(seed), p = new Float32Array(count);
    for (let i = 0; i < count; i++) p[i] = (next() | 0) * 2 ** -31;
    return p;
}

function matmulRef(l, m, n, A, B) {
    const C = new Float32Array(l * n);
    for (let i = 0; i < l; i++)
        for (let k = 0; k < m; k++) {
            const aik = A[i * m + k];
            for (let j = 0; j < n; j++) C[i * n + j] = Math.fround(C[i * n + j] + Math.fround(aik * B[k * n + j]));
        }
    return C;
}

const CHECK_SIZES = [[1, 1, 1], [7, 13, 5], [33, 17, 65], [67, 131, 45], [130, 70, 200]];

export async function benchMain(log, sizes) {
    const ctx = await createContext();
    log(`# adapter: ${ctx.adapter.info?.description || ctx.adapter.info?.vendor || "?"}`);
    if (typeof navigator.userAgent === "string") log(`# user agent: ${navigator.userAgent}`);
    log(`# timestamp-query: ${ctx.hasTimestamp}`);
    for (const [name, k] of Object.entries(KERNELS)) {
        const code = await loadShader(k.file);
        let ok = true;
        for (const [l, m, n] of CHECK_SIZES) {
            const A = fillSmallInt(l * m, 1), B = fillSmallInt(m * n, 2);
            const { C } = await runMatmul(ctx, code, k.block, l, m, n, A, B);
            const R = matmulRef(l, m, n, A, B);
            if (!C.every((x, i) => x === R[i])) {
                log(`# FAIL ${name}: l=${l} m=${m} n=${n}`);
                ok = false;
            }
        }
        log(`# check ${name.padEnd(24)} ${ok ? "OK" : "FAIL"}`);
    }
    if (sizes.length) log("n\tkernel\tGFLOP/s");
    let warned = false;
    for (const n of sizes) {
        const A = fillRandom(n * n, 3), B = fillRandom(n * n, 4);
        for (const [name, k] of Object.entries(KERNELS)) {
            const code = await loadShader(k.file);
            await runMatmul(ctx, code, k.block, n, n, n, A, B, 1);          // 1 回目は捨てる
            const { sec, gpuSec, hostRepeated } = await runMatmul(ctx, code, k.block, n, n, n, A, B, 10, 1.0);
            if (gpuSec !== null && hostRepeated && !warned) {
                log(`# warning: timestamp-query (${gpuSec.toPrecision(3)} s/dispatch) disagrees with host clock; using host clock over >= 1 s`);
                warned = true;
            }
            log(`${n}\t${name}\t${(2 * n ** 3 / sec * 1e-9).toFixed(1)}`);
        }
    }
}
