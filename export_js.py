import json
import torch
from stable_baselines3 import PPO


def extract_policy_weights(model_path: str = "t1_ppo_final.zip") -> list[dict]:
    model = PPO.load(model_path, device="cpu")
    policy = model.policy

    layers = []
    for module in policy.mlp_extractor.policy_net:
        if isinstance(module, torch.nn.Linear):
            layers.append({
                "type": "linear",
                "weight": module.weight.detach().numpy().tolist(),
                "bias": module.bias.detach().numpy().tolist()
            })
        elif isinstance(module, torch.nn.Tanh):
            layers.append({"type": "tanh"})
        elif isinstance(module, torch.nn.ReLU):
            layers.append({"type": "relu"})

    action_net = policy.action_net
    layers.append({
        "type": "linear",
        "weight": action_net.weight.detach().numpy().tolist(),
        "bias": action_net.bias.detach().numpy().tolist()
    })

    return layers


JS_TEMPLATE = r"""(() => {
  if (window.stopT1Bot) window.stopT1Bot();

  const WEIGHTS = __WEIGHTS_JSON__;

  function predictAction(obs) {
    let x = obs;
    for (const layer of WEIGHTS) {
      if (layer.type === 'linear') {
        const out = new Array(layer.bias.length);
        for (let i = 0; i < layer.bias.length; i++) {
          let sum = layer.bias[i];
          const wRow = layer.weight[i];
          for (let j = 0; j < x.length; j++) {
            sum += wRow[j] * x[j];
          }
          out[i] = sum;
        }
        x = out;
      } else if (layer.type === 'tanh') {
        x = x.map(v => Math.tanh(v));
      } else if (layer.type === 'relu') {
        x = x.map(v => Math.max(0, v));
      }
    }
    return x[1] > x[0] ? 1 : 0;
  }

  const gameCanvas = document.querySelector('canvas');
  const glProto = WebGL2RenderingContext.prototype;
  const origSubData = glProto.bufferSubData;

  const hud = document.createElement('div');
  hud.style.cssText = `
    position: fixed; top: 8px; left: 50%; transform: translateX(-50%);
    background: rgba(15, 23, 42, 0.94); color: #f8fafc; font-family: monospace;
    font-size: 12px; font-weight: bold; padding: 6px 14px; border-radius: 999px;
    border: 1px solid #38bdf8; z-index: 99999; display: flex; align-items: center; gap: 8px;
  `;
  hud.innerHTML = `
    <span id="ai-status">🤖 T1 RL Agent 대기 중</span>
    <button id="ai-toggle" style="background:#38bdf8;color:#0f172a;border:none;border-radius:4px;padding:2px 8px;font-weight:bold;cursor:pointer;">자동 ON</button>
    <span style="color:#94a3b8;">지연:</span>
    <button id="lat-minus" style="background:#334155;color:#fff;border:none;border-radius:4px;padding:2px 6px;cursor:pointer;">-2ms</button>
    <span id="lat-val" style="color:#4ade80;min-width:42px;text-align:center;">2ms</span>
    <button id="lat-plus" style="background:#334155;color:#fff;border:none;border-radius:4px;padding:2px 6px;cursor:pointer;">+2ms</button>
    <button id="ai-stop" style="background:#e11d48;color:#fff;border:none;border-radius:4px;padding:2px 8px;cursor:pointer;">종료</button>
  `;
  document.body.appendChild(hud);

  const statusEl = hud.querySelector('#ai-status');
  const toggleBtn = hud.querySelector('#ai-toggle');
  const latValEl = hud.querySelector('#lat-val');

  const GAME_INIT_W = 160.0;
  const BLOCK_H = 26.0;
  const SPEED_NORM_DIV = 1850.0;

  const state = {
    running: true,
    active: true,
    latencyMs: 2.0,
    prevMovingX: null,
    prevMovingCy: null,
    prevTime: null,
    lastTargetCx: null,
    cooldownUntil: 0,
    drops: 0,
    maxSpeed: 0
  };

  hud.querySelectorAll('button').forEach(btn => {
    btn.addEventListener('mousedown', e => e.preventDefault());
  });

  toggleBtn.onclick = () => {
    state.active = !state.active;
    toggleBtn.textContent = state.active ? '자동 ON' : '일시정지';
    toggleBtn.style.background = state.active ? '#38bdf8' : '#f59e0b';
    if (gameCanvas) gameCanvas.focus({ preventScroll: true });
  };
  hud.querySelector('#lat-minus').onclick = () => {
    state.latencyMs = Math.max(0, state.latencyMs - 2);
    latValEl.textContent = `${state.latencyMs}ms`;
    if (gameCanvas) gameCanvas.focus({ preventScroll: true });
  };
  hud.querySelector('#lat-plus').onclick = () => {
    state.latencyMs = Math.min(60, state.latencyMs + 2);
    latValEl.textContent = `${state.latencyMs}ms`;
    if (gameCanvas) gameCanvas.focus({ preventScroll: true });
  };
  hud.querySelector('#ai-stop').onclick = () => window.stopT1Bot();

  function triggerDrop() {
    const targetEl = gameCanvas || document.querySelector('canvas');
    if (!targetEl) return;
    if (document.activeElement !== targetEl) {
      targetEl.focus({ preventScroll: true });
    }
    const keyOpts = { key: ' ', code: 'Space', keyCode: 32, which: 32, bubbles: true, cancelable: true };
    targetEl.dispatchEvent(new KeyboardEvent('keydown', keyOpts));
    setTimeout(() => {
      targetEl.dispatchEvent(new KeyboardEvent('keyup', keyOpts));
    }, 25);
  }

  function extractTopRows(f32) {
    const numTris = Math.floor(f32.length / 32);
    const rows = [];

    for (let t = 0; t < numTris; t++) {
      const base = t * 32;
      const a = f32[base], b = f32[base + 1], c = f32[base + 2], d = f32[base + 3];
      const tx = f32[base + 4], ty = f32[base + 5];

      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      for (let v = 0; v < 3; v++) {
        const lx = f32[base + 8 + v * 2];
        const ly = f32[base + 9 + v * 2];
        const wx = a * lx + c * ly + tx;
        const wy = b * lx + d * ly + ty;
        if (wx < minX) minX = wx;
        if (wx > maxX) maxX = wx;
        if (wy < minY) minY = wy;
        if (wy > maxY) maxY = wy;
      }

      const w = maxX - minX;
      const h = maxY - minY;
      if (Math.abs(h - BLOCK_H) > 0.4 || w < 3.0 || w > 170.0) continue;

      const cx = (minX + maxX) * 0.5;
      const cy = (minY + maxY) * 0.5;
      if (cx < 10.0 || cx > 530.0) continue;

      let matchedRow = null;
      for (let r = rows.length - 1; r >= 0; r--) {
        if (Math.abs(rows[r].cy - cy) <= 2.0) {
          matchedRow = rows[r];
          break;
        }
      }

      if (matchedRow) {
        if (w > matchedRow.w) {
          matchedRow.cx = cx;
          matchedRow.cy = cy;
          matchedRow.w = w;
        }
      } else {
        rows.push({ cx, cy, w, h });
      }
    }

    rows.sort((a, b) => a.cy - b.cy);
    return rows;
  }

  function processBatch(f32) {
    const now = performance.now();
    const rows = extractTopRows(f32);
    if (rows.length < 2) return false;

    const moving = rows[0];
    const target = rows[1];
    const dy = target.cy - moving.cy;

    if (Math.abs(dy - BLOCK_H) > 4.0 || moving.w > target.w + 2.0) return false;

    if (rows.length === 2 && target.cy > 550.0) {
      state.lastTargetCx = target.cx;
    }

    if (state.lastTargetCx !== null && Math.abs(target.cx - state.lastTargetCx) > 85.0) {
      return false;
    }
    state.lastTargetCx = target.cx;

    if (now < state.cooldownUntil) {
      state.prevMovingX = null;
      state.prevMovingCy = null;
      state.prevTime = null;
      return true;
    }

    if (
      state.prevMovingX === null ||
      state.prevMovingCy === null ||
      state.prevTime === null ||
      Math.abs(moving.cy - state.prevMovingCy) > 8.0
    ) {
      state.prevMovingX = moving.cx;
      state.prevMovingCy = moving.cy;
      state.prevTime = now;
      return true;
    }

    const dtSec = (now - state.prevTime) / 1000.0;
    if (dtSec <= 0.002 || dtSec > 0.08) {
      state.prevMovingX = moving.cx;
      state.prevMovingCy = moving.cy;
      state.prevTime = now;
      return true;
    }

    const vx = (moving.cx - state.prevMovingX) / dtSec;
    const absVx = Math.abs(vx);

    if (absVx < 80 || absVx > 2400) {
      state.prevMovingX = moving.cx;
      state.prevMovingCy = moving.cy;
      state.prevTime = now;
      return true;
    }

    if (absVx > state.maxSpeed) state.maxSpeed = absVx;

    const dx = (target.cx - moving.cx) / GAME_INIT_W;
    const vxNorm = vx / SPEED_NORM_DIV;
    const wNorm = target.w / GAME_INIT_W;
    const prevDx = (target.cx - state.prevMovingX) / GAME_INIT_W;
    const dtNorm = dtSec / (1.0 / 60.0);
    const latencyNorm = (state.latencyMs / 1000.0) / 0.030;

    const obs = [dx, vxNorm, wNorm, prevDx, dtNorm, latencyNorm];
    const action = predictAction(obs);

    state.prevMovingX = moving.cx;
    state.prevMovingCy = moving.cy;
    state.prevTime = now;

    const widthPct = Math.round((target.w / GAME_INIT_W) * 100);
    statusEl.textContent = `🤖 투하:${state.drops} | 너비:${widthPct}% | 속도:${absVx.toFixed(0)} (최고:${state.maxSpeed.toFixed(0)})`;

    if (state.active && action === 1 && Math.abs(moving.cx - target.cx) < 115) {
      triggerDrop();
      state.drops++;
      state.cooldownUntil = now + 220;
      state.prevMovingX = null;
      state.prevMovingCy = null;
    }
    return true;
  }

  let frameBatches = [];
  let flushScheduled = false;

  function flushFrameBatches() {
    const batches = frameBatches;
    frameBatches = [];
    flushScheduled = false;
    if (!state.running || batches.length === 0) return;

    if (batches.length >= 2) {
      if (!processBatch(batches[1])) {
        processBatch(batches[0]);
      }
    } else {
      processBatch(batches[0]);
    }
  }

  glProto.bufferSubData = function (target, dstOffset, srcData, srcOffset, length) {
    if (state.running && target === 34962 && srcData && srcData.buffer) {
      const bpe = srcData.BYTES_PER_ELEMENT || 1;
      const byteStart = (srcData.byteOffset || 0) + (srcOffset || 0) * bpe;
      const byteLen = length !== undefined ? length * bpe : (srcData.byteLength - (srcOffset || 0) * bpe);
      const aligned = Math.floor(byteLen / 4) * 4;

      if (aligned > 0 && aligned <= 400000) {
        const f32 = new Float32Array(srcData.buffer.slice(byteStart, byteStart + aligned));
        frameBatches.push(f32);

        if (!flushScheduled) {
          flushScheduled = true;
          queueMicrotask(flushFrameBatches);
        }
      }
    }
    return origSubData.apply(this, arguments);
  };

  if (gameCanvas) gameCanvas.focus({ preventScroll: true });

  window.stopT1Bot = () => {
    state.running = false;
    glProto.bufferSubData = origSubData;
    hud.remove();
  };
})();
"""


if __name__ == "__main__":
    layers = extract_policy_weights("t1_ppo_final.zip")
    weights_json = json.dumps(layers, separators=(",", ":"))
    js_code = JS_TEMPLATE.replace("__WEIGHTS_JSON__", weights_json)

    with open("browser_bot.js", "w", encoding="utf-8") as f:
        f.write(js_code)

    print("✅ 포트폴리오용 browser_bot.js 빌드 완료!")