#!/usr/bin/env bash
set -Eeuo pipefail

HOUSE_NAME="Netwice"
PROJECT_NAME="Quality Gate"
SIGNATURE_LINE="Built with craft • Shipped with pride"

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

# ---------------------------
# Colors (TTY only)
# ---------------------------
if [[ -t 1 ]]; then
  RED=$'\033[31m'; GRN=$'\033[32m'; YEL=$'\033[33m'; BLU=$'\033[34m'
  MAG=$'\033[35m'; CYN=$'\033[36m'; BOLD=$'\033[1m'; DIM=$'\033[2m'
  RST=$'\033[0m'
else
  RED=""; GRN=""; YEL=""; BLU=""; MAG=""; CYN=""; BOLD=""; DIM=""; RST=""
fi

# ---------------------------
# Helpers / UI
# ---------------------------
has_cmd() { command -v "$1" >/dev/null 2>&1; }
hr() { printf "${DIM}────────────────────────────────────────────────────────────${RST}\n"; }
pad2() { printf "%-2s" "$1"; }

now_ms() {
  local v
  v="$(date +%s%3N 2>/dev/null || true)"
  if [[ -n "$v" ]]; then
    printf "%s" "$v"
    return 0
  fi
  python -c "import time; print(int(time.time()*1000))"
}

fmt_ms() {
  local ms="$1"
  if (( ms < 1000 )); then
    printf "%dms" "$ms"
  else
    local s=$(( ms / 1000 ))
    local r=$(( ms % 1000 ))
    printf "%d.%03ds" "$s" "$r"
  fi
}

banner() {
  printf "\n${BOLD}${MAG}"
  cat <<'EOF'
███╗   ██╗███████╗████████╗██╗    ██╗██╗ ██████╗███████╗
████╗  ██║██╔════╝╚══██╔══╝██║    ██║██║██╔════╝██╔════╝
██╔██╗ ██║█████╗     ██║   ██║ █╗ ██║██║██║     █████╗
██║╚██╗██║██╔══╝     ██║   ██║███╗██║██║██║     ██╔══╝
██║ ╚████║███████╗   ██║   ╚███╔███╔╝██║╚██████╗███████╗
╚═╝  ╚═══╝╚══════╝   ╚═╝    ╚══╝╚══╝ ╚═╝ ╚═════╝╚══════╝
EOF
  printf "${RST}\n"
  printf "${BOLD}%s${RST} — ${DIM}%s${RST}\n" "$HOUSE_NAME" "$PROJECT_NAME"
  printf "${DIM}%s${RST}\n" "$SIGNATURE_LINE"
  hr
}

section() { printf "\n${BOLD}${CYN}%s${RST}\n" "$1"; hr; }
ok()   { printf "${GRN}✔${RST} %s\n" "$1"; }
warn() { printf "${YEL}⚠${RST} %s\n" "$1"; }
fail() { printf "${RED}✖${RST} %s\n" "$1"; }

_spinner() {
  local pid="$1"
  local label="$2"
  local frames=( "⠋" "⠙" "⠹" "⠸" "⠼" "⠴" "⠦" "⠧" "⠇" "⠏" )
  local i=0
  while kill -0 "$pid" 2>/dev/null; do
    printf "\r${DIM}%s${RST} %s" "${frames[i]}" "$label"
    i=$(( (i + 1) % ${#frames[@]} ))
    sleep 0.08
  done
  printf "\r"
}

# ---------------------------
# Machine detection (CPU/RAM/GPU)
# ---------------------------
detect_cpu() {
  if has_cmd wmic; then
    local name cores threads
    name="$(wmic cpu get Name /value 2>/dev/null | tr -d '\r' | sed -n 's/^Name=//p' | head -n1)"
    cores="$(wmic cpu get NumberOfCores /value 2>/dev/null | tr -d '\r' | sed -n 's/^NumberOfCores=//p' | head -n1)"
    threads="$(wmic cpu get NumberOfLogicalProcessors /value 2>/dev/null | tr -d '\r' | sed -n 's/^NumberOfLogicalProcessors=//p' | head -n1)"
    [[ -n "$name" ]] && printf "%s (%sC/%sT)" "$name" "${cores:-?}" "${threads:-?}" && return 0
  fi

  if has_cmd lscpu; then
    local model threads
    model="$(lscpu 2>/dev/null | sed -n 's/^Model name:[[:space:]]*//p' | head -n1)"
    threads="$(lscpu 2>/dev/null | sed -n 's/^CPU(s):[[:space:]]*//p' | head -n1)"
    [[ -n "$model" ]] && printf "%s (threads: %s)" "$model" "${threads:-?}" && return 0
  fi

  if [[ -r /proc/cpuinfo ]]; then
    local model
    model="$(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2- | sed 's/^[[:space:]]*//')"
    [[ -n "$model" ]] && printf "%s" "$model" && return 0
  fi

  printf "Unknown CPU"
}

detect_ram() {
  # Windows (try wmic first)
  if has_cmd wmic; then
    local bytes gb
    bytes="$(wmic computersystem get TotalPhysicalMemory /value 2>/dev/null | tr -d '\r' | sed -n 's/^TotalPhysicalMemory=//p' | head -n1)"
    if [[ -n "$bytes" ]]; then
      gb=$(( bytes / 1024 / 1024 / 1024 ))
      printf "%s GB" "$gb"
      return 0
    fi
  fi

  # Windows fallback: PowerShell (modern, reliable)
  if has_cmd powershell.exe; then
    local bytes gb
    bytes="$(powershell.exe -NoProfile -Command \
      "[Console]::Write((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory)" \
      2>/dev/null | tr -d '\r')"
    if [[ "$bytes" =~ ^[0-9]+$ ]]; then
      gb=$(( bytes / 1024 / 1024 / 1024 ))
      printf "%s GB" "$gb"
      return 0
    fi
  fi

  # Linux
  if has_cmd free; then
    local total
    total="$(free -h 2>/dev/null | awk '/^Mem:/ {print $2}' | head -n1)"
    [[ -n "$total" ]] && printf "%s" "$total" && return 0
  fi

  # macOS
  if has_cmd sysctl; then
    local bytes gb
    bytes="$(sysctl -n hw.memsize 2>/dev/null || true)"
    if [[ -n "$bytes" ]]; then
      gb=$(( bytes / 1024 / 1024 / 1024 ))
      printf "%s GB" "$gb"
      return 0
    fi
  fi

  printf "Unknown RAM"
}

detect_gpu() {
  if has_cmd nvidia-smi; then
    local line
    line="$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null | head -n1)"
    if [[ -n "$line" ]]; then
      printf "NVIDIA %s" "$line"
      return 0
    fi
  fi

  if has_cmd wmic; then
    local gpus
    gpus="$(wmic path win32_VideoController get Name /value 2>/dev/null | tr -d '\r' | sed -n 's/^Name=//p' | sed '/^$/d' | paste -sd'; ' -)"
    [[ -n "$gpus" ]] && printf "%s" "$gpus" && return 0
  fi

  if has_cmd lspci; then
    local g
    g="$(lspci 2>/dev/null | grep -Ei 'vga|3d|display' | head -n1 || true)"
    [[ -n "$g" ]] && printf "%s" "$g" && return 0
  fi

  printf "No GPU detected (or tools unavailable)"
}

# ---------------------------
# CUDA existence / availability (system + Python)
# ---------------------------
detect_cuda_system() {
  # Prints short status line about CUDA on the system
  if has_cmd nvidia-smi; then
    local v
    v="$(nvidia-smi 2>/dev/null | tr -d '\r' | grep -oE 'CUDA Version: *[0-9]+\.[0-9]+' | head -n1 | sed 's/ *$//')"
    if [[ -n "$v" ]]; then
      printf "%s (driver OK)" "$v"
      return 0
    fi
    printf "nvidia-smi present (driver OK)"
    return 0
  fi

  # Windows Toolkit check (optional)
  if [[ -d "/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA" ]]; then
    printf "CUDA Toolkit installed (path present)"
    return 0
  fi

  # Linux toolkit check
  if [[ -d "/usr/local/cuda" ]]; then
    printf "CUDA Toolkit installed (/usr/local/cuda)"
    return 0
  fi

  printf "Not detected"
}

detect_cuda_in_python() {
  # NOTE: This only reports PyTorch CUDA availability if torch is installed
  python - <<'PY' 2>/dev/null || true
import importlib.util, sys

torch_spec = importlib.util.find_spec("torch")
if torch_spec is None:
    print("PyTorch: not installed")
    sys.exit(0)

import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA devices: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f" - [{i}] {torch.cuda.get_device_name(i)}")
PY
}

# ---------------------------
# Runner (logging + spinner + timing)
# ---------------------------
TOTAL_START="$(now_ms)"
PASSED=0
FAILED=0
STEP_NO=0
LOG_DIR="${TMPDIR:-/tmp}/netwice_preflight_logs"
mkdir -p "$LOG_DIR"

run_step() {
  STEP_NO=$((STEP_NO + 1))
  local label="$1"; shift
  local log="$LOG_DIR/step_${STEP_NO}.log"
  local start end dur rc

  start="$(now_ms)"

  printf "${BLU}▶${RST} (%s) %s${DIM} …${RST}\n" "$(pad2 "$STEP_NO")" "$label"
  printf "${DIM}  ↳ log:${RST} %s\n" "$log"

  set +e
  ( "$@" ) >"$log" 2>&1 &
  local pid=$!
  _spinner "$pid" "$label"
  wait "$pid"
  rc=$?
  set -e

  end="$(now_ms)"
  dur=$(( end - start ))

  if [[ $rc -eq 0 ]]; then
    PASSED=$((PASSED + 1))
    printf "${GRN}  ✅ PASS${RST} ${DIM}(%s)${RST} %s\n" "$(fmt_ms "$dur")" "$label"
    return 0
  fi

  FAILED=$((FAILED + 1))
  printf "${RED}  ❌ FAIL${RST} ${DIM}(%s)${RST} %s\n" "$(fmt_ms "$dur")" "$label"

  if grep -q "ModuleNotFoundError: No module named 'soundfile'" "$log"; then
    printf "\n${YEL}${BOLD}Dependency hint:${RST} missing ${BOLD}soundfile${RST}\n"
    printf "${DIM}Fix:${RST} ${BOLD}python -m pip install soundfile${RST}\n"
    printf "${DIM}If Windows complains about a libsndfile DLL:${RST}\n"
    printf "  - conda: ${BOLD}conda install -c conda-forge libsndfile pysoundfile${RST}\n"
    printf "  - MSYS2: ${BOLD}pacman -S mingw-w64-x86_64-libsndfile${RST}\n"
  fi

  printf "\n${RED}${BOLD}Last lines of output:${RST}\n"
  hr
  tail -n 60 "$log" || true
  hr
  return "$rc"
}

env_panel() {
  printf "${BOLD}${CYN}Environment${RST}\n"
  hr

  if activate_venv; then
    ok "Virtualenv: ${VIRTUAL_ENV}"
  else
    warn "Virtualenv: not found (.venv/venv/backend/.venv/backend/venv) — using system Python"
  fi

  printf "${DIM}Python:${RST} %s\n" "$(python -V 2>&1)"
  printf "${DIM}Python path:${RST} %s\n" "$(command -v python || true)"
  printf "${DIM}OS:${RST} %s\n" "$(uname -a 2>/dev/null || true)"
  hr

  printf "${BOLD}${CYN}Machine${RST}\n"
  hr
  printf "${DIM}CPU:${RST} %s\n" "$(detect_cpu)"
  printf "${DIM}RAM:${RST} %s\n" "$(detect_ram)"
  printf "${DIM}GPU:${RST} %s\n" "$(detect_gpu)"
  hr

  printf "${BOLD}${CYN}CUDA${RST}\n"
  hr
  printf "${DIM}System CUDA:${RST} %s\n" "$(detect_cuda_system)"
  printf "${DIM}Python CUDA:${RST}\n"
  if python -c "import sys" >/dev/null 2>&1; then
    detect_cuda_in_python | sed 's/^/  /'
  else
    warn "Python not available to probe CUDA"
  fi
  hr
}

# ---------------------------
# Main
# ---------------------------
banner
env_panel

section "Test Suite"
run_step "Python unit tests" python -m unittest discover -s backend/tests -v || true

section "Bytecode / Syntax"
run_step "Compile all (backend + frontend)" python -m compileall backend frontend || true

section "Linting"
run_step "Ruff check" ruff check backend/tests backend/core/auth.py backend/core/observability.py backend/core/api || true

section "Import Order"
run_step "Isort (check-only)" isort --check-only backend/tests backend/core/auth.py backend/core/observability.py backend/core/api/schemas.py || true

section "Type Checking"
run_step "Mypy" mypy backend/core/auth.py backend/core/observability.py backend/core/api/schemas.py --ignore-missing-imports || true

TOTAL_END="$(now_ms)"
TOTAL_DUR=$(( TOTAL_END - TOTAL_START ))

printf "\n${BOLD}${CYN}Summary${RST}\n"
hr
printf "${GRN}Passed:${RST} %d\n" "$PASSED"
printf "${RED}Failed:${RST}  %d\n" "$FAILED"
printf "${DIM}Total time:${RST} %s\n" "$(fmt_ms "$TOTAL_DUR")"
printf "${DIM}Logs:${RST} %s\n" "$LOG_DIR"
hr

if [[ "$FAILED" -eq 0 ]]; then
  printf "${GRN}${BOLD}All checks passed.${RST} ${DIM}Signed by ${HOUSE_NAME}.${RST}\n"
  hr
  exit 0
else
  printf "${RED}${BOLD}Quality gate failed.${RST} ${DIM}Fix issues and rerun.${RST}\n"
  hr
  exit 1
fi
