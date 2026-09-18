// Deno から走らせる：deno run --unstable-webgpu --allow-read deno_main.js [n ...]
import { benchMain } from "./matmul.js";

await benchMain(console.log, Deno.args.map(Number));
