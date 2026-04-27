# aimip-data

Tooling to build a virtual catalog of the [AIMIP](https://s3.eu-dkrz-1.dkrz.cloud/) S3 archive (`ai-mip` bucket) using **VirtualiZarr → icechunk**, exposed to users via **classic Intake** hierarchical YAMLs:

```python
import intake
cat = intake.open_catalog("s3://ai-mip/catalog/CMIP6/catalog.yaml")
ds  = cat['CMIP6']['AIMIP']['NVIDIA']['cBottle-1-3']['aimip-p2k']['r1i1p1f1']['Amon']['gn'].to_dask()
```

Phase 1 design and task list: [`docs/plans/2026-04-27-aimip-virtualizarr.md`](docs/plans/2026-04-27-aimip-virtualizarr.md).
