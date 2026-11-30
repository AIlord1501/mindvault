"use strict";

const { spawnSync } = require("node:child_process");
const fs = require("node:fs");
const path = require("node:path");

function findCachedElectronZip(cacheDir) {
  if (!cacheDir || !fs.existsSync(cacheDir)) {
    return null;
  }
  const matches = [];
  for (const entry of fs.readdirSync(cacheDir, { withFileTypes: true })) {
    const fullPath = path.join(cacheDir, entry.name);
    if (entry.isDirectory()) {
      const nested = findCachedElectronZip(fullPath);
      if (nested) {
        matches.push(nested);
      }
    } else if (/^electron-v.*-win32-.*\.zip$/i.test(entry.name)) {
      matches.push(fullPath);
    }
  }
  matches.sort();
  return matches.length > 0 ? matches[matches.length - 1] : null;
}

function ensureElectronBinary() {
  if (process.platform !== "win32") {
    return;
  }
  const elDir = path.resolve(__dirname, "..", "node_modules", "electron");
  const indexJs = path.join(elDir, "index.js");
  const distDir = path.join(elDir, "dist");
  const exePath = path.join(distDir, "electron.exe");
  const pathTxt = path.join(elDir, "path.txt");

  if (!fs.existsSync(indexJs)) {
    return;
  }
  if (fs.existsSync(exePath) && fs.existsSync(pathTxt)) {
    return;
  }

  const localAppData = process.env.LOCALAPPDATA || "";
  const cacheDir = path.join(localAppData, "electron", "Cache");
  const zipPath = findCachedElectronZip(cacheDir);
  if (!zipPath) {
    return;
  }

  const pyScript = [
    "import pathlib, shutil, sys, zipfile",
    "z, el_dir = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])",
    "dist = el_dir / 'dist'",
    "dist.mkdir(parents=True, exist_ok=True)",
    "with zipfile.ZipFile(z) as zf: zf.extractall(dist)",
    "dts = dist / 'electron.d.ts'",
    "if dts.exists(): shutil.move(str(dts), str(el_dir / 'electron.d.ts'))",
    "(el_dir / 'path.txt').write_text('electron.exe', encoding='utf-8')"
  ].join("; ");

  const pythonCmd = process.env.MINDVAULT_PYTHON || "python";
  const res = spawnSync(pythonCmd, ["-c", pyScript, zipPath, elDir], {
    stdio: "inherit",
    shell: false
  });
  if (res.status !== 0 && !fs.existsSync(exePath)) {
    process.stderr.write("Warning: could not finish extracting Electron binary from cache.\n");
  }
}

ensureElectronBinary();
