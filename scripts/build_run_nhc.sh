#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#
# 在 Docker 构建阶段内编译 run_nhc 节点检查工具。
# 用法: build_run_nhc.sh
# 前置: /src/run_nhc 已由 workflow 检出（不包含 .git）
# 产物: /out/node_check（node_check 冻结产物）和 /out/run_nhc（setuid 包装程序）

set -euo pipefail

if (( $# != 0 )); then
    echo "Usage: $0" >&2
    exit 2
fi

if [[ ! -d /src/run_nhc/node_check ]]; then
    echo "Error: /src/run_nhc not found; checkout run_nhc into .ci/run_nhc before docker build" >&2
    exit 1
fi

# run_nhc 仓库没有 requirements.txt；全量扫描 import 后必需的第三方只有 requests
# (redis / urllib3 在源码中均为 try/except 可选依赖, urllib3 随 requests 安装)
# pip 源由公共构建阶段的 ~/.pip/pip.conf 提供。
python3 -m pip install --no-cache-dir \
    --extra-index-url https://mirrors.aliyun.com/pypi/simple/ \
    --trusted-host mirrors.aliyun.com \
    'pyinstaller==6.11.1' 'requests==2.32.3'

rm -rf /src/run_nhc_bin.spec /src/pyi /src/pyi-work /out/node_check /out/run_nhc

cat > /src/run_nhc_bin.spec <<'PYINSTALLER_SPEC'
src = '/src/run_nhc'
nc = src + '/node_check'
datas = [(nc + '/etc', 'etc'), (nc + '/tools', 'tools'), (nc + '/version', '.')]
def analyze(script):
    return Analysis([nc + '/' + script], pathex=[src], datas=datas,
                    hiddenimports=[], hookspath=[], hooksconfig={},
                    runtime_hooks=[], excludes=[], noarchive=False)
a_check = analyze('checkstatus.py')
a_gen = analyze('generate_template.py')
def make_exe(analysis, name):
    return EXE(PYZ(analysis.pure), analysis.scripts, [], exclude_binaries=True,
               name=name, debug=False, bootloader_ignore_signals=False,
               strip=False, upx=False, console=True)
exe_check = make_exe(a_check, 'checkstatus')
exe_gen = make_exe(a_gen, 'generate_template')
coll = COLLECT(exe_check, a_check.binaries, a_check.datas,
               exe_gen, a_gen.binaries, a_gen.datas,
               strip=False, upx=False, upx_exclude=[], name='bin')
PYINSTALLER_SPEC

mkdir -p /src/pyi-work /out/node_check/log
python3 -m PyInstaller --clean --noconfirm \
    --distpath /src/pyi --workpath /src/pyi-work \
    /src/run_nhc_bin.spec
cp -a /src/pyi/bin /out/node_check/bin
find /out/node_check/bin/_internal -type f -name 'readline*.so' -delete
cp -a /src/run_nhc/node_check/etc /out/node_check/etc

# setuid wrapper
cat > /tmp/run_nhc_wrapper.c <<'WRAPPER_SOURCE'
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

int main(int argc, char *argv[]) {
    if (setgid(0) != 0 || setuid(0) != 0) {
        perror("failed to acquire root privileges");
        return 126;
    }
    umask(022);
    setenv("PATH", "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin", 1);
    unsetenv("IFS"); unsetenv("LD_PRELOAD"); unsetenv("LD_LIBRARY_PATH");
    unsetenv("PYTHONPATH"); unsetenv("PYTHONHOME");
    char **args = calloc((size_t)argc + 1, sizeof(char *));
    if (args == NULL) { perror("failed to allocate argument vector"); return 125; }
    args[0] = "/opt/run_nhc/node_check/bin/checkstatus";
    for (int i = 1; i < argc; ++i) { args[i] = argv[i]; }
    execv(args[0], args);
    fprintf(stderr, "failed to execute %s: %s\n", args[0], strerror(errno));
    return errno == ENOENT ? 127 : 126;
}
WRAPPER_SOURCE

gcc -O2 -Wall -Wextra -Werror /tmp/run_nhc_wrapper.c -o /out/run_nhc
rm -f /tmp/run_nhc_wrapper.c
