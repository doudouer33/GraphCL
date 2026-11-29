#!/bin/bash
# 构建参考环境到 tests/semisupervised_TU/_ref/（不进 git）：
#   _ref/tg110/     PyG 1.1.0 源码（pip download），包名 torch_geometric -> tg110
#   _ref/stubs/     导入时需要、GraphCL 路径不用的模块桩（torch_cluster 等）
#   _ref/orig_pre/、_ref/orig_ft/   移植前的原代码（git show 9df0b2a，一行不改，只把 torch_geometric 换成 tg110）
#   _ref/refdata/<DS>/raw          软链接到 unsupervised_TU 的 raw（1.1.0 的 raw_dir 是 root/raw）
# 参考环境垫片（只改参考实现，不改被测代码）：scatter_ 去掉 torch_scatter 2.x 已删除的 fill_value；见 ref_env.py
set -e
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd); R=$HERE/_ref
PIP=${PIP:-/media/data/conda/dengxin/graphcl/bin/pip}
ORIG_COMMIT=9df0b2a   # semisupervised_TU 移植前的最后一个提交
rm -rf "$R" && mkdir -p "$R/dl" "$R/stubs" "$R/orig_pre" "$R/orig_ft"
"$PIP" download --no-deps --no-binary :all: torch_geometric==1.1.0 -d "$R/dl" -q
tar xzf "$R/dl/torch_geometric-1.1.0.tar.gz" -C "$R/dl"
cp -r "$R/dl/torch_geometric-1.1.0/torch_geometric" "$R/tg110"
grep -rl torch_geometric "$R/tg110" | xargs sed -i 's/torch_geometric/tg110/g'
python3 - "$R/tg110/utils/scatter.py" <<'PY'
import sys
p = sys.argv[1]; s = open(p).read()
old = "    out = op(src, index, 0, None, dim_size, fill_value)\n"
assert old in s
s = s.replace(old, "    # [参考环境垫片] torch_scatter 2.x 去掉了 fill_value 参数；GraphCL 只用 'add'，旧版 fill_value=0 与新版默认相同\n    assert name == 'add'\n    out = op(src, index, 0, None, dim_size)\n")
open(p, 'w').write(s)
PY
for m in torch_cluster torch_spline_conv plyfile rdflib; do
  printf 'def __getattr__(name):\n    def _stub(*a, **k):\n        raise RuntimeError("stub %%s.%%s used" %% (__name__, name))\n    return _stub\n' > "$R/stubs/$m.py"
done
for pair in pre-training:orig_pre finetuning:orig_ft; do
  src=${pair%%:*}; dst=${pair##*:}
  for f in $(git -C "$REPO" ls-tree --name-only $ORIG_COMMIT semisupervised_TU/$src/ | grep '\.py$'); do
    git -C "$REPO" show $ORIG_COMMIT:$f | sed 's/torch_geometric/tg110/g' > "$R/$dst/$(basename $f)"
  done
done
for D in NCI1 COLLAB; do mkdir -p "$R/refdata/$D"; ln -sfn "$REPO/unsupervised_TU/data/$D/$D/raw" "$R/refdata/$D/raw"; done
cp "$HERE/ref_env.py" "$R/ref_env.py"
echo "参考环境已建好: $R"; ls "$R"
