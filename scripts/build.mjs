import { cp, mkdir, readFile, rm, writeFile } from "node:fs/promises";
const esc = (s) => s.replace(/[&<>"']/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
await rm("dist",{recursive:true,force:true});
await mkdir("dist",{recursive:true});
await cp("img.png","dist/img.png");
const readme = await readFile("README.md","utf8");
await writeFile("dist/index.html",`<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>SAIProject</title><style>body{max-width:900px;margin:0 auto;padding:32px;font-family:ui-sans-serif,system-ui;color:#17202a;line-height:1.6}img{max-width:100%;border:1px solid #d7dee7;border-radius:8px}pre{white-space:pre-wrap;background:#f4f6f8;padding:18px;border-radius:8px}</style></head><body><pre>${esc(readme)}</pre><img src="/img.png" alt="Look closer"></body></html>`);

