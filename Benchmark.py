import itertools, os, subprocess, sys, time

PATH = 'raw_records/points.csv'
SIZES = [1_000_000, 5_000_000, None]          # None = full file
KEYS = ['match_id', 'sets_p1', 'sets_p2', 'games_p1', 'games_p2']
TEXT = {'games_p1': 'str', 'games_p2': 'str'}

def run(framework, path):
    # Same task in each: read the CSV and find the last seq of every game
    if framework == 'pandas':
        import pandas as pd
        start = time.perf_counter()
        df = pd.read_csv(path, usecols=KEYS + ['seq'], dtype=TEXT)
        df.groupby(KEYS)['seq'].max()
    elif framework == 'dask':
        import dask.dataframe as dd
        from dask.distributed import Client
        client = Client(n_workers=2, threads_per_worker=4)
        start = time.perf_counter()
        df = dd.read_csv(path, usecols=KEYS + ['seq'], dtype={**TEXT, 'seq': 'float64'})
        df.groupby(KEYS)['seq'].max(split_out=8).compute()
    else:
        from pyspark.sql import SparkSession
        spark = (SparkSession.builder.master('local[8]')
                 .config('spark.driver.memory', '4g').getOrCreate())
        start = time.perf_counter()
        df = spark.read.csv(path, header=True, inferSchema=True, quote='"', escape='"')
        df.groupBy(KEYS).agg({'seq': 'max'}).write.format('noop').mode('overwrite').save()
    print(f"TIME {time.perf_counter() - start:.1f}", flush=True)

def measure(framework, path):
    import psutil
    proc = subprocess.Popen([sys.executable, __file__, framework, path],
                            stdout=subprocess.PIPE, text=True)
    parent, peak = psutil.Process(proc.pid), 0
    while proc.poll() is None:                 # includes Dask workers and the Spark JVM
        total = 0
        try:
            for p in [parent] + parent.children(recursive=True):
                total += p.memory_info().rss
        except psutil.Error:
            pass
        peak = max(peak, total)
        time.sleep(0.1)
    times = [line.split()[1] for line in proc.stdout.read().splitlines() if line.startswith('TIME')]
    return (times[0] if times else 'failed'), peak / 1e9

if __name__ == '__main__':
    if len(sys.argv) == 3:
        run(sys.argv[1], sys.argv[2])
    else:
        for size in SIZES:
            path = PATH
            if size:
                path = f'bench_{size}.csv'
                with open(PATH) as src, open(path, 'w') as out:
                    out.writelines(itertools.islice(src, size + 1))
            with open(path) as f:
                rows = sum(1 for _ in f) - 1
            for fw, workers in [('pandas', 1), ('dask', 2), ('spark', 8)]:
                t, mem = measure(fw, path)
                print(f"{fw:7s} & {rows:,} & {workers} & {t} & {mem:.2f} \\\\", flush=True)
            if size:
                os.remove(path)