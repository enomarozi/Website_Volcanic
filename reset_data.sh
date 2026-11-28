#!/bin/bash

set -euo pipefail

BASE_DIR="/var/www/html/Website_Volcanic"
DB="$BASE_DIR/volcanic.db"
METEO="$BASE_DIR/data/meteorology"
SIM="$BASE_DIR/data/simulations"

cd "$BASE_DIR"

if [[ ! -f "$DB" ]]; then
    echo "[ERROR] Database tidak ditemukan."
    exit 1
fi

for DIR in "$METEO" "$SIM"; do
    if [[ ! -d "$DIR" || -L "$DIR" ]]; then
        echo "[ERROR] Direktori tidak valid: $DIR"
        exit 1
    fi
done

echo "============================================"
echo " WEBSITE VOLCANIC - CLEANUP"
echo "============================================"

echo ""
echo "[1/5] Database sebelum cleanup"

sqlite3 -header -column "$DB" "
SELECT 'users' AS tabel, COUNT(*) AS total FROM users
UNION ALL
SELECT 'meteorology_datasets', COUNT(*) FROM meteorology_datasets
UNION ALL
SELECT 'simulations', COUNT(*) FROM simulations
UNION ALL
SELECT 'simulation_results', COUNT(*) FROM simulation_results;
"

echo ""
echo "Storage sebelum cleanup:"
du -sh "$METEO" "$SIM"

echo ""
echo "Seluruh data meteorologi dan simulasi akan dihapus."
echo "Akun pengguna, terrain dan landcover dipertahankan."
read -r -p "Ketik YES untuk melanjutkan: " CONFIRM

if [[ "$CONFIRM" != "YES" ]]; then
    echo "Cleanup dibatalkan."
    exit 0
fi

echo ""
echo "[2/5] Menghapus history database"

sqlite3 -bail "$DB" <<'SQL'
PRAGMA foreign_keys = ON;
PRAGMA busy_timeout = 5000;

BEGIN IMMEDIATE;

DELETE FROM simulation_results;
DELETE FROM simulations;
DELETE FROM meteorology_datasets;

COMMIT;
SQL

echo "[OK] History database dihapus"

echo ""
echo "[3/5] Menghapus file meteorologi dan simulasi"

find "$METEO" -mindepth 1 \
    ! -name '.gitkeep' \
    ! -name '.gitignore' \
    -delete

find "$SIM" -mindepth 1 \
    ! -name '.gitkeep' \
    ! -name '.gitignore' \
    -delete

mkdir -p "$METEO/.noaa_cache"
mkdir -p "$METEO/.acquire_jobs"
mkdir -p "$SIM"

echo "[OK] File meteorologi dihapus"
echo "[OK] Cache GFS/GDAS dihapus"
echo "[OK] Download jobs dihapus"
echo "[OK] File hasil simulasi dihapus"

echo ""
echo "[4/5] Optimasi database"

sqlite3 -bail "$DB" "VACUUM;"

echo "[OK] Database optimized"

echo ""
echo "[5/5] Database setelah cleanup"

sqlite3 -header -column "$DB" "
SELECT 'users' AS tabel, COUNT(*) AS total FROM users
UNION ALL
SELECT 'meteorology_datasets', COUNT(*) FROM meteorology_datasets
UNION ALL
SELECT 'simulations', COUNT(*) FROM simulations
UNION ALL
SELECT 'simulation_results', COUNT(*) FROM simulation_results;
"

echo ""
echo "Storage setelah cleanup:"
du -sh "$BASE_DIR/data/"*

echo ""
echo "============================================"
echo " CLEANUP COMPLETE"
echo "============================================"
echo "Meteorology history : CLEARED"
echo "Simulation history  : CLEARED"
echo "Simulation results  : CLEARED"
echo "NOAA cache          : CLEARED"
echo "Acquisition jobs    : CLEARED"
echo "Users               : PRESERVED"
echo "Terrain             : PRESERVED"
echo "Landcover           : PRESERVED"
echo "============================================"
