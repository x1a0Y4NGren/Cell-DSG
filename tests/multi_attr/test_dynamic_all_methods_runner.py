#!/usr/bin/env python3
"""Black-box orchestration tests for the complete Phase 5.2 runner."""

import argparse
import hashlib
import os
import pathlib
import re
import shutil
import struct
import subprocess
import tempfile
import textwrap
import unittest


class DynamicAllMethodsRunnerTest(unittest.TestCase):
    runner: pathlib.Path

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.temp.name)
        self.build = self.root / "build" / "apps"; self.build.mkdir(parents=True)
        self.calls = self.root / "calls.txt"
        self.data = self.root / "data.bin"; self.query = self.root / "query.bin"
        self.attrs = self.root / "attrs.bin"; self.gt = self.root / "gt"; self.gt.mkdir()
        self.data.write_bytes(struct.pack("<II", 4, 1) + struct.pack("<4f", *range(4)))
        self.query.write_bytes(struct.pack("<II", 1, 1) + struct.pack("<f", 0))
        self.attrs.write_bytes(b"ATTR")
        self._write_stubs()

    def tearDown(self): self.temp.cleanup()

    def _stub(self, name):
        path = self.build / name
        path.write_text(textwrap.dedent("""\
            #!/usr/bin/env python3
            import hashlib, os, pathlib, struct, sys
            name=pathlib.Path(sys.argv[0]).name; args=sys.argv[1:]
            pathlib.Path(os.environ['CALLS']).open('a').write(name+' '+ ' '.join(args)+'\\n')
            def val(key): return args[args.index(key)+1]
            if name == 'generate_dynamic_label_split':
                if os.environ.get('FAIL_STUB') == name: raise SystemExit(19)
                if '--verify' not in args:
                    for key, labels in (('-initial_labels_path',(0,1)),('-remaining_labels_path',(2,3))):
                        p=pathlib.Path(val(key)); p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(struct.pack('<IIQ',0x4C425344,1,len(labels))+struct.pack('<%dI'%len(labels),*labels))
                    pathlib.Path(val('-sidecar_path')).write_text(
                        'format_version=1\\n'
                        f'initial_path={pathlib.Path(val("-initial_labels_path")).resolve()}\\n'
                        f'remaining_path={pathlib.Path(val("-remaining_labels_path")).resolve()}\\n')
                raise SystemExit(0)
            if os.environ.get('FAIL_STUB') == name: raise SystemExit(19)
            if name.startswith('build_'):
                key='-index_dir' if '-index_dir' in args else '-index_path'; p=pathlib.Path(val(key));
                if key == '-index_dir':
                    p.mkdir(parents=True,exist_ok=True)
                    if 'prefilter' in name:
                        (p/'meta.bin').write_text('m'); (p/'entries.bin').write_text('e')
                    elif 'cell' in name:
                        segment=int(val('-segments_per_attr')); attr_dim=int(val('-attr_dim'))
                        header=struct.pack('<IIQQIIIQQIIIfIQ',0x43445347,2,int(val('-N')),2,1,attr_dim,
                          segment,segment**(attr_dim-1),int(val('-min_cell_size')),int(val('-k')),
                          int(val('-ef_construction')),int(val('-ef_max')),float(val('-alpha')),int(val('-seed')),0)
                        dimensions=b''.join(struct.pack('<ii',0,0)+b''.join(struct.pack('<iiB',0,0,0) for _ in range(segment)) for _ in range(attr_dim-1))
                        records=struct.pack('<Q',2)+struct.pack('<QQQB',0,0,1,1)+struct.pack('<QQQB',1,1,1,1)
                        (p/'meta.bin').write_bytes(header+dimensions+records); (p/'cell_labels.bin').write_bytes(b'labels')
                    else: (p/'artifact').write_text('x')
                else: p.parent.mkdir(parents=True,exist_ok=True); p.write_text('x')
                side='-sidecar_path'
                if side in args:
                    def sha(path):
                        return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
                    initial, remaining = val('-initial_labels_path'), val('-remaining_labels_path')
                    common={'format_version':'1','N':val('-N'),'seed':val('-seed'),
                            'initial_count':'2','remaining_count':'2',
                            'initial_sha256':sha(initial),'remaining_sha256':sha(remaining)}
                    if 'prefilter' in name:
                        fields=common|{'method':'Dynamic-Prefiltering-Indexed','attr_dim':val('-attr_dim'),
                          'dataset_sha256':sha(val('-dataset_path')),'attr_sha256':sha(val('-attrs_path')),
                          'snapshot_size_bytes':str(sum(x.stat().st_size for x in p.iterdir())),
                          'meta_sha256':sha(p/'meta.bin'),'entries_sha256':sha(p/'entries.bin')}
                    elif 'hnsw' in name:
                        fields=common|{'method':'Dynamic-HNSW-PostFiltering','M':val('-M'),
                          'ef_construction':val('-ef_construction'),'index_size_bytes':str(p.stat().st_size),'index_sha256':sha(p)}
                    elif 'primary' in name:
                        fields=common|{'method':'Dynamic-Primary-DSG','index_size_bytes':str(p.stat().st_size),'index_sha256':sha(p)}
                    else:
                        record=f'artifact\\n{(p/\"artifact\").stat().st_size}\\n{sha(p/\"artifact\")}\\n'
                        fields={'format_version':'1','method':'Rebuild-WinFilter-style',
                          'dataset_sha256':sha(val('-dataset_path')),'attr_sha256':sha(val('-attrs_path')),
                          'initial_sha256':sha(initial),'remaining_sha256':sha(remaining),'N':val('-N'),
                          'attr_dim':val('-attr_dim'),'seed':val('-seed'),'min_node_size':val('-min_node_size'),
                          'M':val('-M'),'ef_construction':val('-ef_construction'),'initial_count':'2',
                          'remaining_count':'2','partial_size_bytes':str((p/'artifact').stat().st_size),
                          'partial_file_count':'1','partial_manifest_sha256':hashlib.sha256(record.encode()).hexdigest()}
                    if os.environ.get('MALFORMED_SIDECAR') == name: fields={'format_version':'1','method':'wrong'}
                    pathlib.Path(val(side)).write_text(''.join(f'{k}={v}\\n' for k,v in fields.items()))
                if os.environ.get('INTERNAL_SYMLINK') == name:
                    external=p.parent/(p.name+'.external'); external.write_text('external')
                    (p/'unsafe-link').symlink_to(external)
                size=p.stat().st_size if p.is_file() else sum(x.stat().st_size for x in p.rglob('*') if x.is_file() and not x.is_symlink())
                if 'prefilter' in name: line=f'[DynamicPrefilterIndexed][Build] BuildTimeMs=1 PartialIndexSizeBytes={size} InitialSize=2 RemainingSize=2'
                elif 'winfilter' in name: line=f'[RebuildWinFilterStyle][Build] InitialBuildTimeMs=1 PartialIndexSizeBytes={size} InitialSize=2 RemainingSize=2'
                elif 'hnsw' in name: line=f'[DynamicHNSW][Build] BuildTimeMs=1 PartialIndexSizeBytes={size} InitialSize=2 RemainingSize=2 Capacity=4'
                elif 'primary' in name: line=f'[DynamicPrimaryDSG][Build] BuildTimeMs=1 PartialIndexSizeBytes={size} InitialSize=2 RemainingSize=2'
                else:
                    segment=int(val('-segments_per_attr')); line=f'[DynamicCellDSG][Build] BuildTimeMs=1 IndexSizeBytes={size} InitialSize=2 RemainingSize=2 TotalCells={segment*segment} NonEmptyCells=2 DsgCells=2 BruteCells=0 AvgCellSize=1 MinCellSize=1 MaxCellSize=1'
                if os.environ.get('MALFORMED_BUILD') == name:
                    if 'prefilter' in name: line=line.replace(f'PartialIndexSizeBytes={size}',f'PartialIndexSizeBytes={size}.5')
                    elif 'hnsw' in name: line=line.replace('Capacity=4','Capacity=3')
                    elif 'primary' in name: line=line.replace('BuildTimeMs=1','BuildTimeMs=0')
                    elif 'winfilter' in name: line=line.replace('RemainingSize=2','RemainingSize=3')
                    else: line += ' Unknown=1'
                print(line)
                raise SystemExit(0)
            if name == 'insert_and_query_dynamic_exact_scan': prefix='DynamicExactScan'; update='[DynamicExactScan][Insert] InsertTimeMs=1 InsertQPS=2000 InsertedCount=2'
            elif 'prefilter' in name: prefix='DynamicPrefilterIndexed'; update='[DynamicPrefilterIndexed][Insert] InsertTimeMs=1 InsertQPS=2000 InsertedCount=2'
            elif 'winfilter' in name: prefix='RebuildWinFilterStyle'; update='[RebuildWinFilterStyle][Update] RebuildTimeMs=1 UpdateQPS=2000 UpdatedCount=2 PartialIndexSizeBytes=1 IndexSizeBytes=2'
            elif 'hnsw' in name: prefix='DynamicHNSW'; update='[DynamicHNSW][Insert] InsertTimeMs=1 InsertQPS=2000 InsertedCount=2'
            elif 'primary' in name: prefix='DynamicPrimaryDSG'; update='[DynamicPrimaryDSG][Insert] InsertTimeMs=1 InsertQPS=2000 InsertedCount=2'
            else: prefix='DynamicCellDSG'; update='[DynamicCellDSG][Insert] InsertTimeMs=1 InsertQPS=2000 InsertedCount=2 BruteToDsgTransitionCount=0'
            if '-full_index_dir' in args:
                p=pathlib.Path(val('-full_index_dir')); p.mkdir(parents=True,exist_ok=True); (p/'full').write_text('x')
                if os.environ.get('INTERNAL_SYMLINK') == name:
                    external=p.parent/(p.name+'.external'); external.write_text('external')
                    (p/'unsafe-link').symlink_to(external)
            partial_size=1
            for option in ('-index_dir','-index_path','-partial_index_dir'):
                if option in args:
                    source=pathlib.Path(val(option))
                    partial_size=source.stat().st_size if source.is_file() else sum(x.stat().st_size for x in source.rglob('*') if x.is_file() and not x.is_symlink())
                    break
            if name == 'insert_and_query_dynamic_exact_scan': print('[DynamicExactScan][BuildContext] InitialSize=2 RemainingSize=2')
            print(update)
            for pct in (1,2,4,8,16,32,64):
                extra=''
                if prefix == 'DynamicPrefilterIndexed': extra=f' PartialIndexSizeBytes={partial_size}'
                elif prefix == 'RebuildWinFilterStyle': extra=f' PartialIndexSizeBytes={partial_size} IndexSizeBytes=2 AvgTouchedNodes=1'
                elif prefix == 'DynamicHNSW' or prefix == 'DynamicPrimaryDSG': extra=f' PartialIndexSizeBytes={partial_size}'
                elif prefix == 'DynamicCellDSG': extra=f' IndexSizeBytes={partial_size} AvgTouchedCells=1'
                print(f'[{prefix}][Query] RangeRatio={pct} QueryRecall=1 QueryQPS=1 QueryLatencyMs=1{extra} AvgCandidateCount=1 AvgReturnedAfterFilter=1 IncompleteQueryCount=0')
        """), newline='\n')
        path.chmod(0o755)

    def _write_stubs(self):
        for name in ('generate_dynamic_label_split', 'insert_and_query_dynamic_exact_scan',
                     'build_dynamic_prefilter_indexed', 'insert_and_query_dynamic_prefilter_indexed',
                     'build_dynamic_hnsw_baseline', 'insert_and_query_dynamic_hnsw_postfilter',
                     'build_dynamic_primary_dsg_baseline', 'insert_and_query_dynamic_primary_dsg',
                     'build_rebuild_winfilter_style_baseline', 'rebuild_and_query_winfilter_style_baseline',
                     'build_dynamic_cell_dsg_index', 'insert_and_query_dynamic_cell_dsg_index'):
            self._stub(name)

    def env(self, **updates):
        def wsl(path): return self.logical_path(path)
        env=os.environ.copy(); env.update({
            'BUILD_DIR':wsl(self.root/'build'), 'RESULT_ROOT':wsl(self.root/'results'),
            'DATASET':'toy', 'N':'4', 'ATTR_DIM':'3', 'SEED':'2025', 'QUERY_NUM':'1', 'QUERY_K':'1',
            'DATASET_PATH':wsl(self.data), 'QUERY_PATH':wsl(self.query), 'ATTRS':wsl(self.attrs),
            'GT_ROOT':wsl(self.gt), 'INITIAL_RATIOS':'0.5', 'SEGMENTS_LIST':'2 4 8',
            'SEARCH_EF':'1', 'CANDIDATE_POOL_SIZE':'1', 'MIN_CELL_SIZE':'1', 'WINFILTER_MIN_NODE_SIZE':'1',
            'CALLS':wsl(self.calls), 'GIT_COMMIT_OVERRIDE':'dynamic-runner-test-commit',
            **updates})
        return env

    def logical_path(self, path):
        text=str(pathlib.Path(path).resolve()).replace('\\','/')
        mount_root='/'+'mnt'+'/'
        return mount_root+text[0].lower()+text[2:] if os.name == 'nt' else text

    def invoke(self, **updates):
        runner_env=self.env(**updates)
        passed={key: runner_env[key] for key in ('BUILD_DIR','RESULT_ROOT','DATASET','N','ATTR_DIM','SEED','QUERY_NUM','QUERY_K','DATASET_PATH','QUERY_PATH','ATTRS','GT_ROOT','INITIAL_RATIOS','SEGMENTS_LIST','SEARCH_EF','CANDIDATE_POOL_SIZE','MIN_CELL_SIZE','WINFILTER_MIN_NODE_SIZE','CALLS','GIT_COMMIT_OVERRIDE','FAIL_STUB','FORCE_REBUILD','FORCE_REGENERATE_SPLIT','MALFORMED_SIDECAR','MALFORMED_BUILD','INTERNAL_SYMLINK') if key in runner_env}
        if os.name == 'nt':
            mount_root='/'+'mnt'+'/'
            root=str(pathlib.Path.cwd()).replace('\\','/'); cwd=mount_root+root[0].lower()+root[2:]
            runner=str(self.runner.resolve()).replace('\\','/'); command=['wsl','--cd',cwd,'env',*[f'{key}={value}' for key,value in passed.items()],'bash',mount_root+runner[0].lower()+runner[2:]]
        else:
            command=['env',*[f'{key}={value}' for key,value in passed.items()],'bash',str(self.runner.resolve())]
        return subprocess.run(command,text=True,capture_output=True,encoding='utf-8',errors='replace')

    def replace_with_symlink(self, path, target, *, directory=False):
        try:
            path.symlink_to(target, target_is_directory=directory)
        except OSError:
            if os.name != 'nt':
                raise
            result = subprocess.run(
                ['wsl', 'ln', '-s', self.logical_path(target), self.logical_path(path)],
                text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def mutate_build_log_with_matching_runner_manifest(self, log, runner, transform):
        old_log, old_runner = log.read_bytes(), runner.read_bytes()
        text = transform(old_log.decode('utf-8'))
        log.write_text(text, encoding='utf-8', newline='\n')
        size, digest = log.stat().st_size, hashlib.sha256(log.read_bytes()).hexdigest()
        runner_text = old_runner.decode('utf-8')
        runner_text, count = re.subn(
            r'(?m)^(build_log=.*)\|[0-9]+\|[0-9a-f]{64}$',
            lambda match: f'{match.group(1)}|{size}|{digest}', runner_text)
        self.assertEqual(count, 1)
        runner.write_text(runner_text, encoding='utf-8', newline='\n')
        return old_log, old_runner

    def artifact_group_snapshot(self, root, key):
        cell = key.startswith('cell_')
        app_config = cell or key.startswith(('prefilter_', 'winfilter_'))
        index = root/'indexes'/(key if cell else key+'.index')
        paths = [index, root/'indexes'/(key+'.app.config' if app_config else key+'.phase51.config'),
                 root/'indexes'/(key+'.runner.config'), root/'logs'/(key+'_build.log')]
        result = {}
        for path in paths:
            if path.is_dir():
                for member in sorted(path.rglob('*')):
                    if member.is_file():
                        result[str(member.relative_to(root))] = member.read_bytes()
            else:
                result[str(path.relative_to(root))] = path.read_bytes()
        return result

    def test_complete_grid_order_shared_split_and_collector_publication(self):
        result=self.invoke(); self.assertEqual(result.returncode,0,result.stderr)
        result_dir=self.root/'results'/'toy_N4_A3_seed2025'; config=(result_dir/'run_config.txt').read_text()
        self.assertIn('methods=Dynamic-Exact-Scan Dynamic-Prefiltering-Indexed Dynamic-HNSW-PostFiltering Dynamic-Primary-DSG Rebuild-WinFilter-style Dynamic-Cell-DSG',config)
        self.assertIn('executables=', config)
        self.assertIn('git_commit=dynamic-runner-test-commit', config)
        expected=' '.join(('Dynamic-Exact-Scan|na|0.5|exact_r050','Dynamic-Prefiltering-Indexed|na|0.5|prefilter_r050','Dynamic-HNSW-PostFiltering|na|0.5|hnsw_r050','Dynamic-Primary-DSG|na|0.5|primary_r050','Rebuild-WinFilter-style|na|0.5|winfilter_r050','Dynamic-Cell-DSG|2|0.5|cell_s2_r050','Dynamic-Cell-DSG|4|0.5|cell_s4_r050','Dynamic-Cell-DSG|8|0.5|cell_s8_r050'))
        self.assertIn('configurations='+expected,config)
        logs=sorted(p.name for p in (result_dir/'logs').iterdir())
        self.assertEqual(logs,sorted(f'{key}_{part}.log' for key in ('exact_r050','prefilter_r050','hnsw_r050','primary_r050','winfilter_r050','cell_s2_r050','cell_s4_r050','cell_s8_r050') for part in ('build','insert_query')))
        calls=self.calls.read_text(); self.assertIn('build_dynamic_prefilter_indexed',calls); self.assertIn('rebuild_and_query_winfilter_style_baseline',calls)
        call_names=[line.split(' ',1)[0] for line in calls.splitlines()]
        self.assertEqual(call_names, [
            'generate_dynamic_label_split', 'generate_dynamic_label_split', 'generate_dynamic_label_split', 'insert_and_query_dynamic_exact_scan',
            'build_dynamic_prefilter_indexed', 'insert_and_query_dynamic_prefilter_indexed',
            'build_dynamic_hnsw_baseline', 'insert_and_query_dynamic_hnsw_postfilter',
            'build_dynamic_primary_dsg_baseline', 'insert_and_query_dynamic_primary_dsg',
            'build_rebuild_winfilter_style_baseline', 'rebuild_and_query_winfilter_style_baseline',
            'build_dynamic_cell_dsg_index', 'insert_and_query_dynamic_cell_dsg_index',
            'build_dynamic_cell_dsg_index', 'insert_and_query_dynamic_cell_dsg_index',
            'build_dynamic_cell_dsg_index', 'insert_and_query_dynamic_cell_dsg_index'])
        split_initial=self.logical_path(result_dir/'splits'/'r050_initial_labels.bin'); split_remaining=self.logical_path(result_dir/'splits'/'r050_remaining_labels.bin')
        for line in calls.splitlines():
            if line.startswith(('insert_and_query','build_dynamic','rebuild_and_query')):
                self.assertIn(split_initial,line); self.assertIn(split_remaining,line)
        hnsw_build = next(line for line in calls.splitlines()
                          if line.startswith('build_dynamic_hnsw_baseline '))
        self.assertNotIn(' -dataset ', hnsw_build)
        self.assertNotIn(' -attrs_path ', hnsw_build)
        self.assertEqual(len((result_dir/'dynamic_all_methods.csv').read_text().splitlines()),57)
        self.assertEqual(len((result_dir/'dynamic_all_methods_summary.csv').read_text().splitlines()),9)
        split_sidecar = (result_dir/'splits'/'r050.phase51.config').read_text()
        self.assertIn(f'initial_path={split_initial}', split_sidecar)
        self.assertIn(f'remaining_path={split_remaining}', split_sidecar)

    def test_new_method_failure_keeps_prior_formal_results_and_skips_collector(self):
        first=self.invoke(); self.assertEqual(first.returncode,0,first.stderr)
        result_dir=self.root/'results'/'toy_N4_A3_seed2025'; old={p.name:p.read_bytes() for p in (result_dir/'run_config.txt',result_dir/'dynamic_all_methods.csv',result_dir/'dynamic_all_methods_summary.csv')}
        self.calls.unlink(); failed=self.invoke(FAIL_STUB='insert_and_query_dynamic_prefilter_indexed')
        self.assertNotEqual(failed.returncode,0); self.assertNotIn('rebuild_and_query_winfilter_style_baseline',self.calls.read_text())
        self.assertEqual(old,{p.name:p.read_bytes() for p in (result_dir/'run_config.txt',result_dir/'dynamic_all_methods.csv',result_dir/'dynamic_all_methods_summary.csv')})

    def test_all_partial_artifacts_reuse_only_with_exact_runner_manifests(self):
        self.assertEqual(self.invoke().returncode, 0)
        self.calls.unlink(); reused = self.invoke(); self.assertEqual(reused.returncode, 0, reused.stderr)
        calls = self.calls.read_text()
        for builder in ('build_dynamic_prefilter_indexed', 'build_dynamic_hnsw_baseline',
                        'build_dynamic_primary_dsg_baseline', 'build_rebuild_winfilter_style_baseline',
                        'build_dynamic_cell_dsg_index'):
            self.assertNotIn(builder, calls)
        indexes = self.root/'results'/'toy_N4_A3_seed2025'/'indexes'
        for manifest, builder in ((indexes/'prefilter_r050.runner.config', 'build_dynamic_prefilter_indexed'),
                                  (indexes/'hnsw_r050.runner.config', 'build_dynamic_hnsw_baseline'),
                                  (indexes/'primary_r050.runner.config', 'build_dynamic_primary_dsg_baseline'),
                                  (indexes/'winfilter_r050.runner.config', 'build_rebuild_winfilter_style_baseline'),
                                  (indexes/'cell_s2_r050.runner.config', 'build_dynamic_cell_dsg_index')):
            with self.subTest(manifest=manifest.name):
                original = manifest.read_bytes(); manifest.write_bytes(b'tampered\n')
                failed = self.invoke(); self.assertNotEqual(failed.returncode, 0)
                self.calls.unlink(missing_ok=True)
                rebuilt = self.invoke(FORCE_REBUILD='1'); self.assertEqual(rebuilt.returncode, 0, rebuilt.stderr)
                self.assertIn(builder, self.calls.read_text())
                # Forced publication restored a complete, reusable generation.
                self.calls.unlink(); self.assertEqual(self.invoke().returncode, 0)
                manifest = indexes / manifest.name
                self.assertNotEqual(manifest.read_bytes(), b'tampered\n')

    def test_builder_and_query_failures_preserve_formal_results(self):
        self.assertEqual(self.invoke().returncode, 0)
        result_dir=self.root/'results'/'toy_N4_A3_seed2025'
        old={p.name:p.read_bytes() for p in (result_dir/'run_config.txt',result_dir/'dynamic_all_methods.csv',result_dir/'dynamic_all_methods_summary.csv')}
        names=('build_dynamic_prefilter_indexed', 'build_dynamic_hnsw_baseline',
               'build_dynamic_primary_dsg_baseline', 'build_rebuild_winfilter_style_baseline',
               'build_dynamic_cell_dsg_index', 'insert_and_query_dynamic_prefilter_indexed',
               'insert_and_query_dynamic_hnsw_postfilter', 'insert_and_query_dynamic_primary_dsg',
               'rebuild_and_query_winfilter_style_baseline', 'insert_and_query_dynamic_cell_dsg_index')
        for name in names:
            with self.subTest(failing=name):
                self.calls.unlink(missing_ok=True)
                failed=self.invoke(FAIL_STUB=name, FORCE_REBUILD='1' if name.startswith('build_') else '0')
                self.assertNotEqual(failed.returncode, 0)
                self.assertEqual(old,{p.name:p.read_bytes() for p in (result_dir/'run_config.txt',result_dir/'dynamic_all_methods.csv',result_dir/'dynamic_all_methods_summary.csv')})

    def test_artifact_and_build_log_tampering_requires_force_rebuild(self):
        self.assertEqual(self.invoke().returncode, 0)
        indexes=self.root/'results'/'toy_N4_A3_seed2025'/'indexes'; logs=self.root/'results'/'toy_N4_A3_seed2025'/'logs'
        mutations=(
            (indexes/'prefilter_r050.index'/'extra', 'build_dynamic_prefilter_indexed'),
            (indexes/'hnsw_r050.index', 'build_dynamic_hnsw_baseline'),
            (logs/'primary_r050_build.log', 'build_dynamic_primary_dsg_baseline'),
            (indexes/'winfilter_r050.index'/'extra', 'build_rebuild_winfilter_style_baseline'),
            (indexes/'cell_s2_r050'/'extra', 'build_dynamic_cell_dsg_index'),
        )
        for target, builder in mutations:
            with self.subTest(target=target.name):
                if target.exists() and target.is_file(): target.write_bytes(target.read_bytes()+b'tampered')
                else: target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(b'tampered')
                failed=self.invoke(); self.assertNotEqual(failed.returncode, 0)
                self.calls.unlink(missing_ok=True)
                rebuilt=self.invoke(FORCE_REBUILD='1'); self.assertEqual(rebuilt.returncode, 0, rebuilt.stderr)
                self.assertIn(builder, self.calls.read_text())

    def test_default_refuses_missing_existing_workload(self):
        mount_root='/'+'mnt'+'/'
        missing=str(self.root/'missing.attr') if os.name != 'nt' else mount_root+str(self.root/'missing.attr').replace('\\','/')[2:]
        missing_gt=str(self.root/'missing-gt') if os.name != 'nt' else mount_root+str(self.root/'missing-gt').replace('\\','/')[2:]
        result=self.invoke(ATTRS=missing,GT_ROOT=missing_gt)
        self.assertNotEqual(result.returncode,0); self.assertIn('multi-attribute dynamic baselines require an existing ATTR/MARG/MANN workload',result.stderr)

    def test_dataset_traversal_is_rejected_before_artifact_creation(self):
        result = self.invoke(DATASET='../escape')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('DATASET', result.stderr)
        self.assertFalse((self.root / 'results').exists())

    def test_split_regeneration_failure_and_active_lock_preserve_generation(self):
        self.assertEqual(self.invoke().returncode, 0)
        result_dir=self.root/'results'/'toy_N4_A3_seed2025'; split_dir=result_dir/'splits'
        old={path.name:path.read_bytes() for path in split_dir.iterdir()}
        failed=self.invoke(FORCE_REGENERATE_SPLIT='1', FAIL_STUB='generate_dynamic_label_split')
        self.assertNotEqual(failed.returncode, 0)
        self.assertEqual(old,{path.name:path.read_bytes() for path in split_dir.iterdir()})
        lock=result_dir/'.run.lock'; lock.mkdir()
        locked=self.invoke(); self.assertNotEqual(locked.returncode, 0)
        self.assertIn('lock', locked.stderr.lower())
        lock.rmdir()

    def test_special_character_result_root_round_trips_through_collector(self):
        root = self.root / 'results = # [ &'
        result = self.invoke(RESULT_ROOT=self.logical_path(root))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((root / 'toy_N4_A3_seed2025' / 'dynamic_all_methods.csv').is_file())

    def test_malformed_method_sidecar_is_rejected_before_publication(self):
        self.assertEqual(self.invoke().returncode, 0)
        result_dir = self.root/'results'/'toy_N4_A3_seed2025'
        old = {p.name:p.read_bytes() for p in (result_dir/'run_config.txt',
              result_dir/'dynamic_all_methods.csv', result_dir/'dynamic_all_methods_summary.csv')}
        failed = self.invoke(FORCE_REBUILD='1', MALFORMED_SIDECAR='build_dynamic_hnsw_baseline')
        self.assertNotEqual(failed.returncode, 0)
        self.assertEqual(old, {p.name:p.read_bytes() for p in (result_dir/'run_config.txt',
              result_dir/'dynamic_all_methods.csv', result_dir/'dynamic_all_methods_summary.csv')})

    def test_internal_symlinks_are_rejected_in_staged_partial_and_full_indexes(self):
        for executable in ('build_dynamic_prefilter_indexed',
                           'rebuild_and_query_winfilter_style_baseline'):
            with self.subTest(executable=executable):
                failed = self.invoke(FORCE_REBUILD='1', INTERNAL_SYMLINK=executable)
                self.assertNotEqual(failed.returncode, 0)

    def test_reused_split_and_index_symlinks_are_rejected(self):
        self.assertEqual(self.invoke().returncode, 0)
        result_dir = self.root/'results'/'toy_N4_A3_seed2025'
        split = result_dir/'splits'/'r050_initial_labels.bin'
        split_copy = split.with_name('external-initial.bin')
        shutil.copy2(split, split_copy); split.unlink()
        self.replace_with_symlink(split, split_copy)
        self.assertNotEqual(self.invoke().returncode, 0)
        split.unlink(); split_copy.replace(split)

        index = result_dir/'indexes'/'prefilter_r050.index'
        member = index/'meta.bin'
        member_copy = index/'external-meta.bin'
        shutil.copy2(member, member_copy); member.unlink()
        self.replace_with_symlink(member, member_copy)
        self.assertNotEqual(self.invoke().returncode, 0)
        member.unlink(); member_copy.replace(member)

        external = index.with_name('external-prefilter-index')
        shutil.copytree(index, external); shutil.rmtree(index)
        self.replace_with_symlink(index, external, directory=True)
        self.assertNotEqual(self.invoke().returncode, 0)

    def test_staged_semantically_malformed_build_logs_preserve_old_groups(self):
        self.assertEqual(self.invoke().returncode, 0)
        result_dir = self.root/'results'/'toy_N4_A3_seed2025'
        cases = (
            ('build_dynamic_prefilter_indexed', 'prefilter_r050'),
            ('build_dynamic_hnsw_baseline', 'hnsw_r050'),
            ('build_dynamic_primary_dsg_baseline', 'primary_r050'),
            ('build_rebuild_winfilter_style_baseline', 'winfilter_r050'),
            ('build_dynamic_cell_dsg_index', 'cell_s2_r050'),
        )
        for executable, key in cases:
            with self.subTest(executable=executable):
                old = self.artifact_group_snapshot(result_dir, key)
                failed = self.invoke(FORCE_REBUILD='1', MALFORMED_BUILD=executable)
                self.assertNotEqual(failed.returncode, 0)
                self.assertEqual(old, self.artifact_group_snapshot(result_dir, key))

    def test_reuse_rejects_semantic_build_log_tampering_even_with_matching_manifest(self):
        self.assertEqual(self.invoke().returncode, 0)
        result_dir = self.root/'results'/'toy_N4_A3_seed2025'
        cases = (
            ('prefilter_r050', lambda text: text.replace('InitialSize=2', 'InitialSize=1')),
            ('hnsw_r050', lambda text: text.replace('Capacity=4', 'Capacity=3')),
            ('primary_r050', lambda text: text.replace('BuildTimeMs=1', 'BuildTimeMs=0')),
            ('winfilter_r050', lambda text: text.replace('PartialIndexSizeBytes=1', 'PartialIndexSizeBytes=2')),
            ('cell_s2_r050', lambda text: text.replace('TotalCells=4', 'TotalCells=5')),
        )
        for key, transform in cases:
            with self.subTest(key=key):
                log = result_dir/'logs'/(key+'_build.log')
                runner = result_dir/'indexes'/(key+'.runner.config')
                old_log, old_runner = self.mutate_build_log_with_matching_runner_manifest(log, runner, transform)
                self.assertNotEqual(self.invoke().returncode, 0)
                log.write_bytes(old_log); runner.write_bytes(old_runner)
        log = result_dir/'logs'/'prefilter_r050_build.log'
        runner = result_dir/'indexes'/'prefilter_r050.runner.config'
        for transform in (lambda text: text.rstrip()+' Unknown=1\n',
                          lambda text: text+text.splitlines()[1]+'\n'):
            old_log, old_runner = self.mutate_build_log_with_matching_runner_manifest(log, runner, transform)
            self.assertNotEqual(self.invoke().returncode, 0)
            log.write_bytes(old_log); runner.write_bytes(old_runner)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--runner',required=True,type=pathlib.Path)
    args,rest=parser.parse_known_args(); DynamicAllMethodsRunnerTest.runner=args.runner
    unittest.main(argv=[__file__,*rest])

if __name__ == '__main__': main()
