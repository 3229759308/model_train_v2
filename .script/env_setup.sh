# Source this file from ~/.zshrc or ~/.bashrc:
#   source /workspace/.script/env_setup.sh
#
# Automatically activates av-* CLI commands ONLY while inside this repository
# (and its subdirectories), and removes them from PATH when leaving.
# Zsh completions live in .script/complete/_* (loaded via fpath).

if [ -n "${ZSH_VERSION:-}" ]; then
    _ARMOR_VISION_SCRIPT_DIR="$(cd -- "$(dirname -- "${(%):-%x}")" && pwd)"
elif [ -n "${BASH_VERSION:-}" ]; then
    _ARMOR_VISION_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
else
    _ARMOR_VISION_SCRIPT_DIR="/workspace/.script"
fi

_ARMOR_VISION_ROOT="$(cd -- "${_ARMOR_VISION_SCRIPT_DIR}/.." && pwd)"
case ":${PATH}:" in
    *":${_ARMOR_VISION_SCRIPT_DIR}:"*) _ARMOR_VISION_ACTIVE=1 ;;
    *) _ARMOR_VISION_ACTIVE=0 ;;
esac

_armor_vision_add_path() {
    case ":${PATH}:" in
        *":${_ARMOR_VISION_SCRIPT_DIR}:"*) ;;
        *) export PATH="${_ARMOR_VISION_SCRIPT_DIR}:${PATH}" ;;
    esac
}

_armor_vision_remove_path() {
    if [ -n "${ZSH_VERSION:-}" ]; then
        path=(${path:#${_ARMOR_VISION_SCRIPT_DIR}})
    else
        local _new_path=":${PATH}:"
        _new_path="${_new_path//:${_ARMOR_VISION_SCRIPT_DIR}:/:}"
        _new_path="${_new_path#:}"
        _new_path="${_new_path%:}"
        export PATH="${_new_path}"
    fi
}

_armor_vision_sync_env() {
    case "${PWD}/" in
        "${_ARMOR_VISION_ROOT}/"*)
            if [ "${_ARMOR_VISION_ACTIVE}" -ne 1 ]; then
                _armor_vision_add_path
                export ARMOR_VISION_PATH="${_ARMOR_VISION_ROOT}"
                _ARMOR_VISION_ACTIVE=1
            fi
            ;;
        *)
            if [ "${_ARMOR_VISION_ACTIVE}" -ne 0 ]; then
                _armor_vision_remove_path
                unset ARMOR_VISION_PATH
                hash -r 2>/dev/null || true
                _ARMOR_VISION_ACTIVE=0
            fi
            ;;
    esac
}

if [ -n "${ZSH_VERSION:-}" ]; then
    autoload -Uz add-zsh-hook
    add-zsh-hook chpwd _armor_vision_sync_env
elif [ -n "${BASH_VERSION:-}" ]; then
    case ";${PROMPT_COMMAND:-};" in
        *";_armor_vision_sync_env;"*) ;;
        *) PROMPT_COMMAND="_armor_vision_sync_env${PROMPT_COMMAND:+;${PROMPT_COMMAND}}" ;;
    esac
fi

# Sync once immediately for the initial working directory
_armor_vision_sync_env
