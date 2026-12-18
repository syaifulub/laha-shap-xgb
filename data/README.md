# Data

The analyses use the public dataset of the randomized trial of active versus sham tDCS combined
with virtual-reality rehabilitation (registration NCT03144102), deposited on Zenodo:

**https://doi.org/10.5281/zenodo.14770480**

Download from that record, into this folder:

| File | What to do | Check |
|---|---|---|
| `Raw_Data.zip` | unzip here, so that `data/Raw_Data/P03 - R/IBEC 3 EEG B.EDF` etc. exist | MD5 `97d38c31ccaf10da395b1c5366b62944` |
| `clinical_data.csv` | place here as `data/clinical_data.csv` | MD5 `cfd2ca3541c02de2e58e86e1b4112900` |

```bash
cd data
md5sum Raw_Data.zip            # macOS: md5 Raw_Data.zip
unzip -q Raw_Data.zip          # creates Raw_Data/
```

The data are not redistributed in this repository; their licence and terms are those of the
Zenodo record. Please cite the original trial and dataset as asked there.

## Files in this folder

`file_manifest.csv` lists the 148 EDF files that the pipeline reads, with patient number and session
code (B baseline, T post-treatment, S and A follow-ups). Split recordings such as
`IBEC 8 EEG BEX_0003.EDF` are mapped to their parent session. The manifest is part of the
code, not of the dataset.

## Interpretation caveats (see the article)

- `Side` in the clinical table is interpreted as lesion laterality; two of 12 side-labelled
  recording folders disagree with it (patients 6 and 7).
- Session T is interpreted as the post-treatment assessment following baseline B.
- Neither interpretation could be confirmed from a codebook.
