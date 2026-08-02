#!/usr/bin/env python3
"""N=64 contract test for Dynamic-Prefiltering-Indexed."""
import argparse
import hashlib
import pathlib
import re
import struct
import subprocess
import sys
import tempfile
import unittest

N, Q, K = 64, 8, 3
RATIOS = (1, 2, 4, 8, 16, 32, 64)

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def vectors(path, rows):
    path.write_bytes(struct.pack("<II", len(rows), len(rows[0])) + struct.pack(f"<{len(rows)*len(rows[0])}f", *(x for r in rows for x in r)))
def attrs(path):
    rows = [[i, i % 8, (i * 3) % 16] for i in range(N)]
    path.write_bytes(struct.pack("<IIQI", 0x41545452, 1, N, 3) + struct.pack(f"<{N*3}i", *(x for r in rows for x in r)))
def name(r, suffix): return f"range_{r:02d}pct_top3_q8_N64_A3_{suffix}.bin"
def workloads(root, points, queries):
    d = root / "toy" / "A3"; d.mkdir(parents=True)
    # Exercise strict dim-0 selection, dim-0/dim-1 lower-index ties, and
    # conjunction rejection after scanning the selected dim-0 range.
    bounds_by_query = [[(0, 3), (0, 7), (0, 15)] for _ in range(2)]
    bounds_by_query += [[(0, 63), (0, 0), (0, 15)] for _ in range(2)]
    bounds_by_query += [[(0, 63), (0, 7), (0, 1)] for _ in range(2)]
    bounds_by_query += [[(0, 23), (0, 2), (0, 15)]]  # dim0/dim1 tie: 24
    bounds_by_query += [[(0, 15), (0, 3), (0, 4)]]   # conjunction trims 16 to 3
    raw = [x for bounds in bounds_by_query for b in bounds for x in b]
    attrs_rows = [[i, i % 8, (i * 3) % 16] for i in range(N)]
    ranked = [sorted((n for n, row in enumerate(attrs_rows) if all(lo <= row[j] <= hi for j, (lo, hi) in enumerate(bounds))), key=lambda n: (sum((points[n][j]-q[j])**2 for j in range(3)), n))[:K] for q, bounds in zip(queries, bounds_by_query)]
    assert all(len(row) == K for row in ranked)
    ns = [n for row in ranked for n in row]
    for r in RATIOS:
        (d/name(r, "ranges")).write_bytes(struct.pack("<IIII", 0x4D415247, 1, Q, 3)+struct.pack(f"<{len(raw)}i",*raw))
        payload=struct.pack(f"<{len(ns)}i",*ns); assert len(payload) == Q*K*4
        (d/name(r, "neighbors")).write_bytes(struct.pack("<IIII", 0x4D414E4E, 1, Q, K)+payload)

class TestPrefilter(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.root=pathlib.Path(self.temp.name)
        self.points=self.root/'data.bin'; self.queries=self.root/'query.bin'; self.attr=self.root/'attrs.bin'; self.gt=self.root/'gt'
        self.rows=[[float(i),float(i%11),float((i*7)%13)] for i in range(N)]
        self.query_rows=[self.rows[i] for i in (0,5,11,19,27,36,47,58)]
        vectors(self.points,self.rows); vectors(self.queries,self.query_rows); attrs(self.attr); workloads(self.gt,self.rows,self.query_rows)
    def tearDown(self): self.temp.cleanup()
    def command(self,*c): return subprocess.run(c,text=True,capture_output=True)
    def split(self, tag='split', seed=2025):
        a,b,s=(self.root/f'{tag}_{x}' for x in ('initial.bin','remaining.bin','sidecar'))
        p=self.command(str(self.generator),'-N','64','-seed',str(seed),'-initial_ratio','0.5','-initial_labels_path',str(a),'-remaining_labels_path',str(b),'-sidecar_path',str(s)); self.assertEqual(p.returncode,0,p.stderr); return a,b,s
    def build(self,a,b,s,d,side): return [str(self.builder),'-dataset','toy','-N','64','-dataset_path',str(self.points),'-attrs_path',str(self.attr),'-attr_dim','3','-initial_labels_path',str(a),'-remaining_labels_path',str(b),'-split_sidecar_path',str(s),'-index_dir',str(d),'-sidecar_path',str(side),'-seed','2025']
    def query(self,a,b,s,d,side): return [str(self.queryexe),'-dataset','toy','-N','64','-dataset_path',str(self.points),'-query_path',str(self.queries),'-attrs_path',str(self.attr),'-attr_dim','3','-initial_labels_path',str(a),'-remaining_labels_path',str(b),'-split_sidecar_path',str(s),'-index_dir',str(d),'-sidecar_path',str(side),'-groundtruth_root',str(self.gt),'-query_num','8','-query_k','3','-seed','2025']
    def test_build_insert_and_exact_query(self):
        a,b,s=self.split(); d=self.root/'partial'; side=self.root/'partial.sidecar'; before=(sha(a),sha(b),sha(s))
        out=self.command(*self.build(a,b,s,d,side)); self.assertEqual(out.returncode,0,out.stdout+out.stderr)
        self.assertRegex(out.stdout,r'^\[DynamicPrefilterIndexed\]\[Build\] BuildTimeMs=[0-9.]+ PartialIndexSizeBytes=\d+ InitialSize=32 RemainingSize=32\n?$')
        partial=(sha(d/'meta.bin'),sha(d/'entries.bin'),sha(side)); out=self.command(*self.query(a,b,s,d,side)); self.assertEqual(out.returncode,0,out.stdout+out.stderr)
        lines=out.stdout.splitlines(); self.assertEqual(len(lines),8,out.stdout); m=re.fullmatch(r'\[DynamicPrefilterIndexed\]\[Insert\] InsertTimeMs=([0-9.]+) InsertQPS=([0-9.]+) InsertedCount=32',lines[0]); self.assertIsNotNone(m)
        ms,qps=map(float,m.groups()); self.assertGreater(ms,0); self.assertGreater(qps,0); self.assertAlmostEqual(qps,32000/ms,delta=max(1e-9,1e-6*32000/ms))
        for line,r in zip(lines[1:],RATIOS):
            m=re.fullmatch(r'\[DynamicPrefilterIndexed\]\[Query\] RangeRatio=([0-9.]+) QueryRecall=([0-9.]+) QueryQPS=([0-9.]+) QueryLatencyMs=([0-9.]+) PartialIndexSizeBytes=(\d+) AvgCandidateCount=([0-9.]+) AvgReturnedAfterFilter=([0-9.]+) IncompleteQueryCount=(\d+)',line); self.assertIsNotNone(m,line)
            ratio,recall,qps,latency,size,candidates,returned,incomplete=m.groups(); self.assertEqual(float(ratio),r); self.assertLessEqual(abs(float(recall)-1),1e-9); self.assertGreater(float(qps),0); self.assertGreater(float(latency),0); self.assertGreater(int(size),0); self.assertEqual(float(candidates),10); self.assertEqual(float(returned),3); self.assertEqual(int(incomplete),0)
        self.assertEqual(before,(sha(a),sha(b),sha(s))); self.assertEqual(partial,(sha(d/'meta.bin'),sha(d/'entries.bin'),sha(side)))

    def test_query_file_may_contain_more_rows_than_query_num(self):
        vectors(self.queries, self.query_rows + [self.rows[7], self.rows[13]])
        a,b,s=self.split(); d=self.root/'partial'; side=self.root/'partial.sidecar'
        built=self.command(*self.build(a,b,s,d,side)); self.assertEqual(built.returncode,0,built.stdout+built.stderr)
        queried=self.command(*self.query(a,b,s,d,side)); self.assertEqual(queried.returncode,0,queried.stdout+queried.stderr)
        lines=queried.stdout.splitlines()
        self.assertEqual(len(lines),8,queried.stdout)
        self.assertTrue(lines[0].startswith('[DynamicPrefilterIndexed][Insert] '))
        self.assertEqual(sum(line.startswith('[DynamicPrefilterIndexed][Query] ') for line in lines),7)

    def test_builder_creates_missing_nested_parent_without_precreating_index(self):
        a,b,s=self.split(); parent=self.root/'nested'/'parent'; d=parent/'partial'; side=parent/'partial.sidecar'
        self.assertFalse(parent.exists())
        out=self.command(*self.build(a,b,s,d,side)); self.assertEqual(out.returncode,0,out.stdout+out.stderr)
        self.assertEqual(sorted(path.name for path in d.iterdir()), ['entries.bin','meta.bin'])
        self.assertTrue(side.is_file())
        fields=dict(line.split('=',1) for line in side.read_text().splitlines())
        self.assertEqual(set(fields), {'format_version','method','N','attr_dim','seed','dataset_sha256','attr_sha256','initial_count','remaining_count','initial_sha256','remaining_sha256','snapshot_size_bytes','meta_sha256','entries_sha256'})
        self.assertEqual(fields['method'], 'Dynamic-Prefiltering-Indexed')
        self.assertEqual(fields['snapshot_size_bytes'], str(sum(path.stat().st_size for path in d.iterdir())))
    def test_rejects_tampered_artifacts_and_output_reuse(self):
        a,b,s=self.split(); d=self.root/'partial'; side=self.root/'side'; self.assertEqual(self.command(*self.build(a,b,s,d,side)).returncode,0)
        self.assertNotEqual(self.command(*self.build(a,b,s,d,side)).returncode,0)
        for path, value in ((self.attr,b'x'),(s,b'x'),(d/'entries.bin',b'x')):
            original=path.read_bytes(); path.write_bytes(original+value); self.assertNotEqual(self.command(*self.query(a,b,s,d,side)).returncode,0); path.write_bytes(original)
        # DSPL fixed header is 32 bytes; duplicate the second payload label and
        # update only the split manifest hash so duplicate validation is reached.
        raw=bytearray(b.read_bytes()); struct.pack_into("<I", raw, 36, struct.unpack_from("<I", raw, 32)[0]); old=sha(b); b.write_bytes(raw); s.write_text(s.read_text().replace(old, sha(b))); self.assertNotEqual(self.command(*self.query(a,b,s,d,side)).returncode,0)

    def test_rejects_strict_sidecar_snapshot_shape_and_cli_inputs(self):
        a,b,s=self.split(); d=self.root/'partial'; side=self.root/'side'; self.assertEqual(self.command(*self.build(a,b,s,d,side)).returncode,0)
        original=side.read_bytes()
        for suffix in (b'unknown=x\n', b'initial_count=32\n'):
            side.write_bytes(original+suffix); self.assertNotEqual(self.command(*self.query(a,b,s,d,side)).returncode,0)
        side.write_bytes(original); (d/'extra.bin').write_bytes(b'x'); self.assertNotEqual(self.command(*self.query(a,b,s,d,side)).returncode,0); (d/'extra.bin').unlink()
        self.queries.write_bytes(self.queries.read_bytes()+b'x'); self.assertNotEqual(self.command(*self.query(a,b,s,d,side)).returncode,0)
        self.assertNotEqual(self.command(*self.build(a,b,s,self.root/'unsafe','',)).returncode,0)
    def test_rejects_conflicting_output_paths_without_artifacts(self):
        a,b,s=self.split(); d=self.root/'conflict'
        for side in (d, d/'sidecar'):
            result=self.command(*self.build(a,b,s,d,side)); self.assertNotEqual(result.returncode,0); self.assertFalse(d.exists())
    def test_rejects_out_of_range_mann_label_before_output(self):
        a,b,s=self.split(); d=self.root/'partial'; side=self.root/'side'; self.assertEqual(self.command(*self.build(a,b,s,d,side)).returncode,0)
        mann=self.gt/'toy'/'A3'/name(1,'neighbors'); raw=bytearray(mann.read_bytes()); struct.pack_into('<i',raw,16,-1); mann.write_bytes(raw)
        result=self.command(*self.query(a,b,s,d,side)); self.assertNotEqual(result.returncode,0); self.assertNotIn('[DynamicPrefilterIndexed][Query]',result.stdout)

class TestRebuildWinFilter(TestPrefilter):
    def build(self,a,b,s,d,side): return [str(self.wbuilder),'-dataset','toy','-N','64','-dataset_path',str(self.points),'-attrs_path',str(self.attr),'-attr_dim','3','-initial_labels_path',str(a),'-remaining_labels_path',str(b),'-split_sidecar_path',str(s),'-index_dir',str(d),'-sidecar_path',str(side),'-min_node_size','4','-M','4','-ef_construction','8','-seed','2025']
    def query(self,a,b,s,d,side): return [str(self.wquery),'-dataset','toy','-N','64','-dataset_path',str(self.points),'-query_path',str(self.queries),'-attrs_path',str(self.attr),'-attr_dim','3','-initial_labels_path',str(a),'-remaining_labels_path',str(b),'-split_sidecar_path',str(s),'-partial_index_dir',str(d),'-sidecar_path',str(side),'-full_index_dir',str(self.root/'full'),'-groundtruth_root',str(self.gt),'-query_num','8','-query_k','3','-search_ef','8','-candidate_pool_size','8','-min_node_size','4','-M','4','-ef_construction','8','-seed','2025']
    def manifest(self, directory):
        files=sorted(p for p in directory.rglob('*') if p.is_file())
        return [(p.relative_to(directory).as_posix(), p.stat().st_size, sha(p)) for p in files]
    def build_partial(self):
        a,b,s=self.split(); partial=self.root/'partial'; side=self.root/'partial.sidecar'
        out=self.command(*self.build(a,b,s,partial,side)); self.assertEqual(out.returncode,0,out.stdout+out.stderr)
        self.assertRegex(out.stdout,r'^\[RebuildWinFilterStyle\]\[Build\] InitialBuildTimeMs=[0-9.]+ PartialIndexSizeBytes=\d+ InitialSize=32 RemainingSize=32\n?$')
        return a,b,s,partial,side
    def test_builder_failure_publishes_no_partial_artifact(self):
        a,b,s=self.split(); partial=self.root/'partial'; side=self.root/'partial.sidecar'
        original=self.attr.read_bytes(); self.attr.write_bytes(b'x')
        result=self.command(*self.build(a,b,s,partial,side)); self.assertNotEqual(result.returncode,0)
        self.assertFalse(partial.exists()); self.assertFalse(side.exists())
        self.attr.write_bytes(original)
    def test_sidecar_publish_failure_rolls_back_the_partial_pair(self):
        a,b,s=self.split(); partial=self.root/'partial'; side=self.root/'partial.sidecar'
        result=self.command(*self.build(a,b,s,partial,side),'-publication_test_fault','sidecar')
        self.assertNotEqual(result.returncode,0); self.assertEqual(result.stdout,'')
        self.assertFalse(partial.exists()); self.assertFalse(side.exists())
    def assert_no_records(self, result):
        self.assertEqual(result.stdout, '')
        self.assertNotIn('[RebuildWinFilterStyle][Update]', result.stdout)
        self.assertNotIn('[RebuildWinFilterStyle][Query]', result.stdout)
    def test_rebuild_records_and_preserves_partial_byte_for_byte(self):
        a,b,s,partial,side=self.build_partial()
        before=(self.manifest(partial), sha(side))
        out=self.command(*self.query(a,b,s,partial,side)); self.assertEqual(out.returncode,0,out.stdout+out.stderr)
        lines=out.stdout.splitlines(); self.assertEqual(len(lines),8,out.stdout)
        m=re.fullmatch(r'\[RebuildWinFilterStyle\]\[Update\] RebuildTimeMs=([0-9.]+) UpdateQPS=([0-9.]+) UpdatedCount=32 PartialIndexSizeBytes=(\d+) IndexSizeBytes=(\d+)',lines[0]); self.assertIsNotNone(m)
        ms,qps,psize,fsize=m.groups(); self.assertGreaterEqual(len(ms.split('.')[1]),12); self.assertGreaterEqual(len(qps.split('.')[1]),12); self.assertGreater(float(ms),0); self.assertAlmostEqual(float(qps),32000/float(ms),delta=max(1e-9,1e-6*32000/float(ms))); self.assertGreater(int(psize),0); self.assertGreater(int(fsize),0)
        for line, ratio in zip(lines[1:], RATIOS):
            parsed=re.fullmatch(r'\[RebuildWinFilterStyle\]\[Query\] RangeRatio=([0-9.]+) QueryRecall=([0-9.]+) QueryQPS=([0-9.]+) QueryLatencyMs=([0-9.]+) PartialIndexSizeBytes=(\d+) IndexSizeBytes=(\d+) AvgTouchedNodes=([0-9.]+) AvgCandidateCount=([0-9.]+) AvgReturnedAfterFilter=([0-9.]+) IncompleteQueryCount=(\d+)', line)
            self.assertIsNotNone(parsed, line)
            value=parsed.groups(); self.assertEqual(float(value[0]), ratio); self.assertGreaterEqual(float(value[1]), 0); self.assertLessEqual(float(value[1]), 1); self.assertGreater(float(value[2]),0); self.assertGreater(float(value[3]),0); self.assertAlmostEqual(float(value[2]),1000/float(value[3]),delta=max(1e-9,1e-6*1000/float(value[3]))); self.assertEqual(int(value[4]),int(psize)); self.assertEqual(int(value[5]),int(fsize)); self.assertGreaterEqual(float(value[6]),0); self.assertGreaterEqual(float(value[7]),0); self.assertGreaterEqual(float(value[8]),0)
        self.assertEqual(before,(self.manifest(partial), sha(side)))
        meta=(self.root/'full'/'meta.bin').read_bytes()
        self.assertEqual(struct.unpack_from('<Q',meta,8)[0],64)
        self.assertEqual(struct.unpack_from('<Q',meta,16)[0],64)
        partial_meta=(partial/'meta.bin').read_bytes()
        self.assertEqual(struct.unpack_from('<Q',partial_meta,8)[0],64)
        self.assertEqual(struct.unpack_from('<Q',partial_meta,16)[0],32)

    def test_strict_sidecar_binds_exact_partial_manifest(self):
        a,b,s,partial,side=self.build_partial()
        expected=['format_version','method','dataset_sha256','attr_sha256','initial_sha256','remaining_sha256','N','attr_dim','seed','min_node_size','M','ef_construction','initial_count','remaining_count','partial_size_bytes','partial_file_count','partial_manifest_sha256']
        self.assertEqual([line.split('=',1)[0] for line in side.read_text().splitlines()],expected)
        original=side.read_bytes(); before=self.manifest(partial)
        for mutation in (lambda: side.write_bytes(original+b'unknown=x\n'), lambda: side.write_bytes(original+b'N=64\n'), lambda: side.write_bytes(b'\n'.join(original.splitlines()[:-1])+b'\n'), lambda: (partial/'extra.bin').write_bytes(b'x')):
            mutation(); result=self.command(*self.query(a,b,s,partial,side)); self.assertNotEqual(result.returncode,0); self.assert_no_records(result)
            side.write_bytes(original); (partial/'extra.bin').unlink(missing_ok=True)
        victim=next(p for p in partial.rglob('*') if p.is_file()); raw=victim.read_bytes(); victim.write_bytes(raw+b'x')
        result=self.command(*self.query(a,b,s,partial,side)); self.assertNotEqual(result.returncode,0); self.assert_no_records(result)
        victim.write_bytes(raw); victim.unlink(); result=self.command(*self.query(a,b,s,partial,side)); self.assertNotEqual(result.returncode,0); self.assert_no_records(result)
        victim.write_bytes(raw); (partial/'unexpected_empty_directory').mkdir(); result=self.command(*self.query(a,b,s,partial,side)); self.assertNotEqual(result.returncode,0); self.assert_no_records(result)
        (partial/'unexpected_empty_directory').rmdir(); self.assertEqual(before,self.manifest(partial))

    def test_rejects_full_path_symlink_alias_of_partial(self):
        a,b,s,partial,side=self.build_partial(); before=(self.manifest(partial),sha(side))
        alias=self.root/'partial_alias'
        try:
            alias.symlink_to(self.root, target_is_directory=True)
        except OSError as error:
            self.skipTest(f'directory symlink unavailable on this platform: {error}')
        command=self.query(a,b,s,partial,side); command[command.index('-full_index_dir')+1]=str(alias/'partial')
        result=self.command(*command); self.assertNotEqual(result.returncode,0); self.assert_no_records(result)
        self.assertEqual(before,(self.manifest(partial),sha(side)))

    def test_validation_failures_preserve_full_and_partial(self):
        a,b,s,partial,side=self.build_partial(); first=self.command(*self.query(a,b,s,partial,side)); self.assertEqual(first.returncode,0,first.stderr)
        full=self.root/'full'; full_before=self.manifest(full); partial_before=(self.manifest(partial),sha(side))
        def failed(mutator, restore):
            mutator()
            result=self.command(*self.query(a,b,s,partial,side)); self.assertNotEqual(result.returncode,0); self.assert_no_records(result); self.assertEqual(full_before,self.manifest(full)); self.assertEqual(partial_before,(self.manifest(partial),sha(side))); restore()
        attr=self.attr.read_bytes(); failed(lambda: self.attr.write_bytes(b'x'), lambda: self.attr.write_bytes(attr))
        data=self.points.read_bytes(); failed(self.points.unlink, lambda: self.points.write_bytes(data))
        marg=self.gt/'toy'/'A3'/name(1,'ranges'); raw=marg.read_bytes(); failed(lambda: marg.write_bytes(raw+b'x'), lambda: marg.write_bytes(raw))
        mann=self.gt/'toy'/'A3'/name(1,'neighbors'); raw=mann.read_bytes(); failed(lambda: mann.write_bytes(raw+b'x'), lambda: mann.write_bytes(raw))

    def test_publication_failure_restores_old_full_or_retains_backup(self):
        a,b,s,partial,side=self.build_partial(); first=self.command(*self.query(a,b,s,partial,side)); self.assertEqual(first.returncode,0,first.stderr)
        full=self.root/'full'; old=self.manifest(full)
        install=self.command(*self.query(a,b,s,partial,side),'-publication_test_fault','install'); self.assertNotEqual(install.returncode,0); self.assert_no_records(install); self.assertEqual(old,self.manifest(full)); self.assertFalse(any(p.name.startswith('full.staging.') for p in self.root.iterdir()))
        both=self.command(*self.query(a,b,s,partial,side),'-publication_test_fault','install_restore'); self.assertNotEqual(both.returncode,0); self.assert_no_records(both)
        backups=sorted(full.parent.glob(full.name+'.backup.*')); self.assertEqual(len(backups),1); self.assertEqual(old,self.manifest(backups[0]))
        self.assertFalse(any(p.name.startswith('full.staging.') for p in self.root.iterdir()))

    def test_unique_staging_does_not_remove_colliding_siblings(self):
        a,b,s=self.split(); partial=self.root/'partial'; side=self.root/'partial.sidecar'
        stale=self.root/'partial.staging'; stale.mkdir(); (stale/'keep').write_text('keep')
        out=self.command(*self.build(a,b,s,partial,side)); self.assertEqual(out.returncode,0,out.stderr); self.assertEqual((stale/'keep').read_text(),'keep')
        full_stale=self.root/'full.staging'; full_stale.mkdir(); (full_stale/'keep').write_text('keep')
        out=self.command(*self.query(a,b,s,partial,side)); self.assertEqual(out.returncode,0,out.stderr); self.assertEqual((full_stale/'keep').read_text(),'keep')
        self.assertFalse(any(p.name.startswith('full.staging.') for p in self.root.iterdir()))

    test_build_insert_and_exact_query = None
    test_query_file_may_contain_more_rows_than_query_num = None
    test_builder_creates_missing_nested_parent_without_precreating_index = None
    test_rejects_tampered_artifacts_and_output_reuse = None
    test_rejects_strict_sidecar_snapshot_shape_and_cli_inputs = None
    test_rejects_conflicting_output_paths_without_artifacts = None
    test_rejects_out_of_range_mann_label_before_output = None

def main():
    p=argparse.ArgumentParser(); p.add_argument('--split-generator',required=True,type=pathlib.Path); p.add_argument('--prefilter-builder',required=True,type=pathlib.Path); p.add_argument('--prefilter-query',required=True,type=pathlib.Path); p.add_argument('--winfilter-builder',required=True,type=pathlib.Path); p.add_argument('--winfilter-query',required=True,type=pathlib.Path); a,_=p.parse_known_args(); TestPrefilter.generator=a.split_generator; TestPrefilter.builder=a.prefilter_builder; TestPrefilter.queryexe=a.prefilter_query; TestRebuildWinFilter.wbuilder=a.winfilter_builder; TestRebuildWinFilter.wquery=a.winfilter_query; unittest.main(argv=[sys.argv[0]])
if __name__=='__main__': main()
