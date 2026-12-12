"""Predeclared matrix, seeds vary initialization and batches only."""
METHODS = ('HeteroFL', 'FedRolex', 'MSCFL', 'SubFLOT', 'Clustered-Prefix', 'ClusFLOT-Unified')
CORE = METHODS[-2:]
SEEDS = {'static': (42,43,44), 'abrupt': (42,43,44), 'gradual': (42,)}
JOBS = {f'{scenario}-{seed}-{method}':(scenario,seed,method)
        for scenario,seeds in SEEDS.items() for seed in seeds for method in METHODS}
REUSE = {f'abrupt-42-{m}' for m in CORE}
NEW = [key for key in JOBS if key not in REUSE]
SHA = '634a02ad6637be1aa72c0980a21512c2099b9b92a85da31c5576791096656e46'
