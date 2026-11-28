import glob
import os

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

# ----------------------------- config ---------------------------------
CSV_FILES = sorted(glob.glob("../../data/*.csv"))
OUT_DIR = "../../data/pyarrow_cache"
BLOCK_BYTES = 256 << 20          # CSV bytes parsed per batch -> roughly one parquet row group
SAMPLE_ROWS = 200_000            # rows used once to decide column types
KEEP_SOURCES = None  # None = keep all rows


def build_column_types(path: str) -> dict:
    """Decide numeric vs string columns from a sample of the first file."""
    sample = pd.read_csv(path, nrows=SAMPLE_ROWS)
    types = {}
    for col, dtype in sample.dtypes.items():
        if pd.api.types.is_bool_dtype(dtype):
            types[col] = pa.bool_()
        elif pd.api.types.is_numeric_dtype(dtype):
            types[col] = pa.float32()          # ints with NaNs become floats anyway
        else:
            types[col] = pa.string()           # source, date, text, ...
    return types


def convert(path: str, column_types: dict):
    out = os.path.join(OUT_DIR, os.path.basename(path).rsplit(".", 1)[0] + ".parquet")
    reader = pacsv.open_csv(
        path,
        read_options=pacsv.ReadOptions(block_size=BLOCK_BYTES),
        convert_options=pacsv.ConvertOptions(column_types=column_types),
    )
    n_in = n_out = 0
    with pq.ParquetWriter(out, reader.schema, compression="zstd") as writer:
        for batch in reader:
            table = pa.Table.from_batches([batch])
            n_in += table.num_rows
            if KEEP_SOURCES is not None:
                table = table.filter(pc.is_in(table["source"], pa.array(KEEP_SOURCES)))
            if table.num_rows:
                writer.write_table(table)       # one row group per CSV block
                n_out += table.num_rows
    print(f"{path}: {n_in} rows read, {n_out} kept -> {out}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    column_types = build_column_types(CSV_FILES[0])
    for path in CSV_FILES:
        convert(path, column_types)


if __name__ == "__main__":
    main()