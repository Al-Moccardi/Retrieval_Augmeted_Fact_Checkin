#!/usr/bin/env bash
set -Eeuo pipefail

# ---------------------------
# Auto-activate virtualenv
# ---------------------------
activate_venv() {
  [[ -n "${VIRTUAL_ENV:-}" ]] && return 0
  local candidates=( ".venv" "venv" "backend/.venv" "backend/venv" )
  for v in "${candidates[@]}"; do
    if [[ -f "$v/Scripts/activate" ]]; then
      # shellcheck disable=SC1090
      source "$v/Scripts/activate"
      return 0
    elif [[ -f "$v/bin/activate" ]]; then
      # shellcheck disable=SC1090
      source "$v/bin/activate"
      return 0
    fi
  done
  return 1
}

has_cmd() { command -v "$1" >/dev/null 2>&1; }

# Colors
if [[ -t 1 ]]; then
  RED=$'\033[31m'; GRN=$'\033[32m'; YEL=$'\033[33m'; CYN=$'\033[36m'; BOLD=$'\033[1m'; DIM=$'\033[2m'; RST=$'\033[0m'
else
  RED=""; GRN=""; YEL=""; CYN=""; BOLD=""; DIM=""; RST=""
fi

hr() { printf "${DIM}────────────────────────────────────────────────────────────${RST}\n"; }
ok() { printf "${GRN}✅ %s${RST}\n" "$1"; }
warn() { printf "${YEL}⚠ %s${RST}\n" "$1"; }
fail() { printf "${RED}❌ %s${RST}\n" "$1"; }
info() { printf "${CYN}ℹ %s${RST}\n" "$1"; }

# ---------------------------
# Attempt to add CUDA Toolkit to PATH (Windows)
# ---------------------------
maybe_add_cuda_to_path_windows() {
  # Only relevant on Windows Git Bash
  if [[ "${OS:-}" != "Windows_NT" ]] && ! uname -a | grep -qi "mingw\|msys\|cygwin"; then
    return 0
  fi

  # Try to locate CUDA installation directory via PowerShell
  if has_cmd powershell.exe; then
    local cuda_root
    cuda_root="$(powershell.exe -NoProfile -Command \
      '$p="C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"; if(Test-Path $p){(Get-ChildItem $p -Directory | Sort-Object Name -Descending | Select-Object -First 1).FullName}else{""}' \
      2>/dev/null | tr -d '\r')"

    if [[ -n "$cuda_root" ]]; then
      # Convert to Git Bash path
      local cuda_bin cuda_libnvvp
      cuda_bin="$(echo "$cuda_root" | sed 's|\\|/|g' | sed 's|^C:|/c|')/bin"
      cuda_libnvvp="$(echo "$cuda_root" | sed 's|\\|/|g' | sed 's|^C:|/c|')/libnvvp"

      # Add if directories exist
      if [[ -d "$cuda_bin" ]]; then
        export PATH="$cuda_bin:$PATH"
        ok "Added CUDA bin to PATH: $cuda_bin"
      fi
      if [[ -d "$cuda_libnvvp" ]]; then
        export PATH="$cuda_libnvvp:$PATH"
        info "Added CUDA libnvvp to PATH: $cuda_libnvvp"
      fi
      return 0
    fi
  fi

  warn "Could not locate CUDA Toolkit directory automatically (this is OK if you only need driver runtime)."
}

# ---------------------------
# Diagnostics
# ---------------------------
check_nvidia_driver() {
  if has_cmd nvidia-smi; then
    ok "nvidia-smi found"
    nvidia-smi | sed -n '1,10p' || true
    return 0
  fi
  fail "nvidia-smi NOT found. Install/update NVIDIA drivers first (CUDA won't work without this)."
  return 1
}

python_cuda_probe() {
  python - <<'PY'
import importlib.util, sys

def p(x): print(x)

torch_spec = importlib.util.find_spec("torch")
if torch_spec is None:
    p("PyTorch: not installed")
    sys.exit(2)

import torch
p(f"PyTorch: {torch.__version__}")
p(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    p(f"CUDA devices: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        p(f" - [{i}] {torch.cuda.get_device_name(i)}")
PY
}

# ---------------------------
# Optional: install CUDA-enabled PyTorch (Windows/Linux)
# ---------------------------
maybe_install_torch_cuda() {
  # This is a "best effort" helper. It does NOT run automatically.
  # Use: ./cuda_enable.sh --install-torch
  local platform
  platform="$(python - <<'PY'
import platform; print(platform.system().lower())
PY
  )"

  warn "Installing a CUDA-enabled PyTorch build (this changes your environment)."

  # For Windows/Linux, use PyTorch official index for CUDA wheels.
  # We use cu121 as a common default. Adjust if you need a different CUDA wheel.
  python -m pip install --upgrade pip

  if [[ "$platform" == "windows" || "$platform" == "linux" ]]; then
    python -m pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
  else
    warn "macOS does not support CUDA. Skipping torch CUDA install."
  fi
}

# ---------------------------
# Main
# ---------------------------
printf "\n${BOLD}${CYN}CUDA Enable / Probe (Netwice)${RST}\n"
hr

if activate_venv; then
  ok "Virtualenv active: ${VIRTUAL_ENV}"
else
  warn "No venv detected. Using system Python."
fi

info "Python: $(python -V 2>&1)"
hr

maybe_add_cuda_to_path_windows
hr

check_nvidia_driver || {
  printf "\n${RED}${BOLD}Result:${RST} CUDA cannot be enabled because NVIDIA driver tools are missing.\n"
  exit 1
}

printf "\n${BOLD}${CYN}Python CUDA Probe${RST}\n"
hr

set +e
probe_out="$(python_cuda_probe 2>&1)"
rc=$?
set -e
printf "%s\n" "$probe_out"

if [[ $rc -eq 0 ]]; then
  printf "\n${GRN}${BOLD}Result:${RST} CUDA is available to PyTorch ✅\n"
  exit 0
elif [[ $rc -eq 2 ]]; then
  printf "\n${YEL}${BOLD}Result:${RST} PyTorch is not installed.\n"
  printf "${DIM}Tip:${RST} install CPU torch or CUDA torch. For CUDA torch run:\n"
  printf "  ${BOLD}bash cuda_enable.sh --install-torch${RST}\n"
  exit 2
else
  printf "\n${YEL}${BOLD}Result:${RST} PyTorch is installed but CUDA is NOT available.\n"
  printf "${DIM}Most common causes:${RST}\n"
  printf "  - CPU-only PyTorch build installed\n"
  printf "  - Driver/CUDA mismatch or missing runtime DLLs\n"
  printf "  - No supported NVIDIA GPU\n\n"
  printf "${DIM}Try installing CUDA-enabled torch (will modify env):${RST}\n"
  printf "  ${BOLD}bash cuda_enable.sh --install-torch${RST}\n"
  exit 3
fi
