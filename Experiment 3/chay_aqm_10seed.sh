#!/usr/bin/env bash
# =============================================================================
# chay_aqm_10seed.sh - Sinh vet NS-3 cho nhom B: 7 co che x seed 1-10, run = 1
#
# Kich ban: simulation_la50_v6b.cc (50 nut, 300 luong ba lop, nut co chai
# 10 Mbps, bo dem 300 goi). Moi lan chay sinh mot tep
#     out_ip_header_{co che}_seed{S}_run1.csv   (khoang 280 MB)
#
# Cach dung (chay o bat ky dau, NS3_DIR tro toi thu muc goc ns-3.42):
#     NS3_DIR=~/ns-allinone-3.42/ns-3.42 DEST=~/vet_ns3 ./chay_aqm_10seed.sh
#
# Bien moi truong (deu tuy chon):
#     NS3_DIR   thu muc goc NS-3 (mac dinh ~/ns-allinone-3.42/ns-3.42)
#     DEST      noi luu vet (mac dinh ./vet_ns3)
#     QDISCS    danh sach co che (mac dinh "droptail codel fqcodel red ared pie cake")
#     SEEDS     danh sach seed  (mac dinh "1 2 3 4 5 6 7 8 9 10")
#     RUN       so run cua bo sinh so ngau nhien (mac dinh 1)
#     P         so lan chay song song (mac dinh 1; may 2 loi, RAM 4 GB nen de 1-2)
#     MIN_MB    vet nho hon nguong nay (MB) bi coi la hong va chay lai (mac dinh 200)
#     SKIP_BUILD=1  bo qua buoc chep .cc vao scratch/ va bien dich
#
# Vet da co (dung ten, >= MIN_MB) duoc BO QUA, nen chay lai lenh nay sau khi bi
# ngat se tiep tuc tu cho dang do. Moi lan chay ghi vao thu muc tam rieng roi
# moi chuyen vao DEST, nen tep do dang khong bao gio mang ten vet hoan chinh.
#
# Nhom A can them vet DropTail seed 11 (danh gia):
#     QDISCS=droptail SEEDS=11 ./chay_aqm_10seed.sh
# =============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NS3_DIR="${NS3_DIR:-$HOME/ns-allinone-3.42/ns-3.42}"
DEST="${DEST:-$PWD/vet_ns3}"
QDISCS="${QDISCS:-droptail codel fqcodel red ared pie cake}"
SEEDS="${SEEDS:-1 2 3 4 5 6 7 8 9 10}"
RUN="${RUN:-1}"
P="${P:-1}"
MIN_MB="${MIN_MB:-200}"
SCEN="simulation_la50_v6b"

if [ ! -x "$NS3_DIR/ns3" ]; then
    echo "[loi] Khong thay $NS3_DIR/ns3. Dat NS3_DIR tro toi thu muc goc ns-3.42." >&2
    exit 1
fi
mkdir -p "$DEST"
DEST="$(cd "$DEST" && pwd)"

# ---- 1. Chep kich ban vao scratch/ va bien dich mot lan --------------------
if [ "${SKIP_BUILD:-0}" != "1" ]; then
    cp "$HERE/$SCEN.cc" "$NS3_DIR/scratch/$SCEN.cc"
    echo "[build] ./ns3 build scratch/$SCEN"
    (cd "$NS3_DIR" && ./ns3 build "scratch/$SCEN")
fi

size_mb() { echo $(( $(stat -c %s "$1") / 1048576 )); }

# ---- 2. Lap danh sach viec, bo qua vet da co -------------------------------
JOBS=()
for q in $QDISCS; do
    for s in $SEEDS; do
        f="$DEST/out_ip_header_${q}_seed${s}_run${RUN}.csv"
        if [ -f "$f" ] && [ "$(size_mb "$f")" -ge "$MIN_MB" ]; then
            echo "[bo qua] $(basename "$f") ($(size_mb "$f") MB)"
        else
            JOBS+=("$q $s")
        fi
    done
done
echo "[ke hoach] ${#JOBS[@]} lan chay, song song P=$P, dich: $DEST"

# ---- 3. Chay -----------------------------------------------------------------
run_one() {
    local q="$1" s="$2"
    local name="out_ip_header_${q}_seed${s}_run${RUN}.csv"
    local tmp
    tmp="$(mktemp -d "$DEST/.tmp_${q}_${s}_XXXX")"
    local t0=$SECONDS
    echo "[chay] $q seed $s"
    if (cd "$NS3_DIR" && ./ns3 run --no-build --cwd="$tmp" \
            "$SCEN --qdisc=$q --seed=$s --run=$RUN") > "$tmp/ns3.log" 2>&1 \
       && [ -f "$tmp/$name" ]; then
        mv "$tmp/$name" "$DEST/$name"
        rm -rf "$tmp"
        echo "[xong] $name ($(( SECONDS - t0 )) s)"
    else
        echo "[LOI] $q seed $s, xem $tmp/ns3.log" >&2
        return 1
    fi
}
export -f run_one
export NS3_DIR DEST RUN SCEN

FAIL=0
if [ "${#JOBS[@]}" -gt 0 ]; then
    printf '%s\n' "${JOBS[@]}" | xargs -P "$P" -L 1 bash -c 'run_one $0 $1' || FAIL=1
fi

# ---- 4. Kiem tra kich thuoc tat ca vet --------------------------------------
echo
echo "[kiem tra] vet trong $DEST (nguong ${MIN_MB} MB)"
MISSING=0
for q in $QDISCS; do
    for s in $SEEDS; do
        f="$DEST/out_ip_header_${q}_seed${s}_run${RUN}.csv"
        if [ ! -f "$f" ]; then
            printf '  %-40s THIEU\n' "$(basename "$f")"; MISSING=$((MISSING + 1))
        elif [ "$(size_mb "$f")" -lt "$MIN_MB" ]; then
            printf '  %-40s %6d MB  NHO BAT THUONG\n' "$(basename "$f")" "$(size_mb "$f")"; MISSING=$((MISSING + 1))
        else
            printf '  %-40s %6d MB  ok\n' "$(basename "$f")" "$(size_mb "$f")"
        fi
    done
done
du -sh "$DEST" | awk '{print "[tong dung luong] " $1}'

if [ "$MISSING" -gt 0 ] || [ "$FAIL" -ne 0 ]; then
    echo "[canh bao] $MISSING vet thieu hoac hong. Chay lai lenh nay de bo sung." >&2
    exit 1
fi
echo "[hoan tat] Du vet. Buoc tiep theo: python phan_tich_aqm_10seed.py --data_dir \"$DEST\" ..."
