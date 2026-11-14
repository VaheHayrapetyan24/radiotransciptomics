"""CT series overrides for patients whose CT series cannot be found by its UID.

Keyed by patient ID; each value is the absolute path of the CT series folder to use.
Commented-out entries are patients without a usable override yet.
"""

MISSING_CT_MAP = {
    "R01-023": "/media/vahe/Samsung SSD980/imaging_project/manifest-1622561851074/NSCLC Radiogenomics/R01-023/04-20-1991-NA-CT ANGIOGRAPHY CHEST-37940/2.000000-0.625  DMPR On  SS50-86093",
    "R01-133": "/media/vahe/Samsung SSD980/imaging_project/manifest-1622561851074/NSCLC Radiogenomics/R01-133/10-31-1995-NA-ThoraxCHESTCONTRAST Adult-60655/3.000000-Chest  1.0  B45f-20952",
    # "R01-147": "",
    # "R01-148": "",
    # "R01-149": "/media/vahe/Samsung SSD980/imaging_project/manifest-1622561851074/NSCLC Radiogenomics/R01-149/05-20-1994-NA-PETCT Lung Cancer-51063/3.000000-CT FUSION-13177",
    # "R01-150": "",
    "R01-151": "/media/vahe/Samsung SSD980/imaging_project/manifest-1622561851074/NSCLC Radiogenomics/R01-151/10-25-1994-NA-PETCT Lung Cancer-00140/3.000000-CT FUSION-96113",
    "R01-152": "/media/vahe/Samsung SSD980/imaging_project/manifest-1622561851074/NSCLC Radiogenomics/R01-152/10-11-1994-NA-PETCT Lung Cancer-04141/3.000000-CT FUSION-51887",
    # "R01-153": "",
    # "R01-154": "",
    # "R01-156": "",
    # 157 has two maps, not sure what to do
    # "R01-157": "/media/vahe/Samsung SSD980/imaging_project/manifest-1622561851074/NSCLC Radiogenomics/R01-157/08-13-1994-NA-All Other Initial Soli-66542/3.000000-CT FUSION-89870",
    # "R01-158": "",
    # "R01-159": "",
    # "R01-160": "/media/vahe/Samsung SSD980/imaging_project/manifest-1622561851074/NSCLC Radiogenomics/R01-160/09-22-1993-NA-PET IMAGE WCT SKULL-T-94915/3.000000-CTSLICES-50591",
}
