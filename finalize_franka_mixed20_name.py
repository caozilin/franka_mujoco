"""Rename only an audited complete mixture, keeping frozen provenance intact."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path

import build_franka_mixed20 as builder
import extend_franka_nominal_dsp16 as extension
import label_franka_nominal_dsp as annotation

FINAL_DATASET = builder.ROOT/'datasets/franka_nominal80_tolerance20'


def finalize(output=builder.OUTPUT):
    output=Path(output).resolve()
    plan=annotation.read(output/'plan.json')
    old=Path(plan['dataset'])
    target=FINAL_DATASET
    if old.parent!=target.parent or old==target or not old.name.startswith('franka_'):
        raise ValueError('Unexpected dataset rename scope')
    receipt_path=output/'rename_receipt.json'
    with ExitStack() as locks:
        extension.lock(locks,output/'.pipeline.lock')
        audit=annotation.read(output/'completion_audit.json')
        if (not audit['complete'] or audit['episodes']!=2500
                or audit['nominal_episodes']!=2000 or audit['tolerance_episodes']!=500):
            raise ValueError('Rename requires the complete audited 2500-episode 80/20 mixture')
        plan_hash=annotation.sha(output/'plan.json')
        if target.exists():
            if old.exists() or not receipt_path.exists():
                raise FileExistsError('Target already exists; refusing to overwrite')
            receipt=annotation.read(receipt_path)
            if receipt['plan_sha256']!=plan_hash or receipt['to']!=str(target):
                raise ValueError('Existing rename receipt belongs to another dataset')
            if receipt.get('complete'):
                return receipt
            extension.lock(locks,target/'.collection.lock')
        else:
            if not old.is_dir() or old.is_symlink():
                raise ValueError('Source dataset missing or indirect')
            extension.lock(locks,old/'.collection.lock')
            receipt=dict(complete=False,from_path=str(old),to=str(target),plan_sha256=plan_hash,
                original_completion_audit_sha256=annotation.sha(output/'completion_audit.json'),
                operation='same-filesystem directory rename, no copy and no old-path symlink',
                requested_name='franka_nominal80_tolerance20')
            annotation.write(receipt_path,receipt)
            old.rename(target)
        # The execution plan and its hash are immutable provenance referenced
        # by the uniform labels. Record relocation separately, never rewrite
        # their historical hash to conceal a changed execution input.
        relocated=dict(plan,dataset=str(target))
        result=builder.audit_dataset(relocated,output)
        for name in ('mixed_dataset_plan.json','collection_plan.json'):
            path=target/name
            if path.exists():
                metadata=annotation.read(path)
                if name=='collection_plan.json':
                    metadata.setdefault('original_collection_dataset_name',metadata.get('dataset_name'))
                    metadata['dataset_name']=target.name
                metadata['dataset']=str(target)
                metadata['relocation_receipt']=str(receipt_path)
                annotation.write(path,metadata)
        receipt.update(complete=True,audit=result,
                       finished_utc=datetime.now(timezone.utc).isoformat())
        annotation.write(receipt_path,receipt)
        annotation.write(target/'path_relocation.json',receipt)
        monitor=output/'monitor.json'
        if monitor.exists():
            metadata=annotation.read(monitor)
            metadata.update(mixed_dataset=str(target),execution_session=None,
                            status='complete; renamed and independently re-audited',
                            rename_receipt=str(receipt_path))
            annotation.write(monitor,metadata)
        return receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=builder.OUTPUT)
    args=parser.parse_args()
    print(finalize(args.output),flush=True)


if __name__=='__main__':
    main()
