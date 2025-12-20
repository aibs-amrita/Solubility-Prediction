import numpy as np
import torch
from tqdm.notebook import tqdm
from rdkit import Chem
from rdkit.Chem import AllChem, MACCSkeys
from rdkit.Chem import rdReducedGraphs
from rdkit.Chem.AtomPairs import Pairs
from rdkit.Avalon.pyAvalonTools import GetAvalonCountFP
from rdkit.ML.Descriptors.MoleculeDescriptors import MolecularDescriptorCalculator
from sklearn import preprocessing
from mordred import Calculator, descriptors
from CDK_pywrapper import CDK, FPType

# --- Initializing Calculators (Best practice to do this once) ---

# Mordred descriptor calculator
mod_calc = Calculator(descriptors, ignore_3D=True)

# RDKit Morgan fingerprint generator
fpgen = AllChem.GetMorganGenerator(radius=2, fpSize=2048)

# RDKit descriptor calculator
def get_chosen_descriptors():
    chosen_descriptors = ['BalabanJ', 'BertzCT', 'Chi0', 'Chi0n', 'Chi0v', 'Chi1', 
        'Chi1n', 'Chi1v', 'Chi2n', 'Chi2v', 'Chi3n', 'Chi3v', 'Chi4n', 'Chi4v', 
        'EState_VSA1', 'EState_VSA10', 'EState_VSA11', 'EState_VSA2', 'EState_VSA3', 
        'EState_VSA4', 'EState_VSA5', 'EState_VSA6', 'EState_VSA7', 'EState_VSA8', 
        'EState_VSA9', 'ExactMolWt', 'FpDensityMorgan1', 'FpDensityMorgan2', 
        'FpDensityMorgan3', 'FractionCSP3', 'HallKierAlpha', 'HeavyAtomCount', 
        'HeavyAtomMolWt', 'Ipc', 'Kappa1', 'Kappa2', 'Kappa3', 'LabuteASA', 
        'MaxAbsEStateIndex', 'MaxAbsPartialCharge', 'MaxEStateIndex', 'MaxPartialCharge', 
        'MinAbsEStateIndex', 'MinAbsPartialCharge', 'MinEStateIndex', 'MinPartialCharge', 
        'MolLogP', 'MolMR', 'MolWt', 'NHOHCount', 'NOCount', 'NumAliphaticCarbocycles', 
        'NumAliphaticHeterocycles', 'NumAliphaticRings', 'NumAromaticCarbocycles', 
        'NumAromaticHeterocycles', 'NumAromaticRings', 'NumHAcceptors', 'NumHDonors', 
        'NumHeteroatoms', 'NumRadicalElectrons', 'NumRotatableBonds', 
        'NumSaturatedCarbocycles', 'NumSaturatedHeterocycles', 'NumSaturatedRings', 
        'NumValenceElectrons', 'PEOE_VSA1', 'PEOE_VSA10', 'PEOE_VSA11', 'PEOE_VSA12', 
        'PEOE_VSA13', 'PEOE_VSA14', 'PEOE_VSA2', 'PEOE_VSA3', 'PEOE_VSA4', 'PEOE_VSA5', 
        'PEOE_VSA6', 'PEOE_VSA7', 'PEOE_VSA8', 'PEOE_VSA9', 'RingCount', 'SMR_VSA1', 
        'SMR_VSA10', 'SMR_VSA2', 'SMR_VSA3', 'SMR_VSA4', 'SMR_VSA5', 'SMR_VSA6', 'SMR_VSA7', 
        'SMR_VSA8', 'SMR_VSA9', 'SlogP_VSA1', 'SlogP_VSA10', 'SlogP_VSA11', 'SlogP_VSA12', 
        'SlogP_VSA2', 'SlogP_VSA3', 'SlogP_VSA4', 'SlogP_VSA5', 'SlogP_VSA6', 'SlogP_VSA7', 
        'SlogP_VSA8', 'SlogP_VSA9', 'TPSA', 'VSA_EState1', 'VSA_EState10', 'VSA_EState2', 
        'VSA_EState3', 'VSA_EState4', 'VSA_EState5', 'VSA_EState6', 'VSA_EState7', 
        'VSA_EState8', 'VSA_EState9', 'fr_Al_COO', 'fr_Al_OH', 'fr_Al_OH_noTert', 'fr_ArN', 
        'fr_Ar_COO', 'fr_Ar_N', 'fr_Ar_NH', 'fr_Ar_OH', 'fr_COO', 'fr_COO2', 'fr_C_O', 
        'fr_C_O_noCOO', 'fr_C_S', 'fr_HOCCN', 'fr_Imine', 'fr_NH0', 'fr_NH1', 'fr_NH2', 
        'fr_N_O', 'fr_Ndealkylation1', 'fr_Ndealkylation2', 'fr_Nhpyrrole', 'fr_SH', 
        'fr_aldehyde', 'fr_alkyl_carbamate', 'fr_alkyl_halide', 'fr_allylic_oxid', 
        'fr_amide', 'fr_amidine', 'fr_aniline', 'fr_aryl_methyl', 'fr_azide', 'fr_azo', 
        'fr_barbitur', 'fr_benzene', 'fr_benzodiazepine', 'fr_bicyclic', 'fr_diazo', 
        'fr_dihydropyridine', 'fr_epoxide', 'fr_ester', 'fr_ether', 'fr_furan', 'fr_guanido', 
        'fr_halogen', 'fr_hdrzine', 'fr_hdrzone', 'fr_imidazole', 'fr_imide', 'fr_isocyan', 
        'fr_isothiocyan', 'fr_ketone', 'fr_ketone_Topliss', 'fr_lactam', 'fr_lactone', 
        'fr_methoxy', 'fr_morpholine', 'fr_nitrile', 'fr_nitro', 'fr_nitro_arom', 
        'fr_nitro_arom_nonortho', 'fr_nitroso', 'fr_oxazole', 'fr_oxime', 
        'fr_para_hydroxylation', 'fr_phenol', 'fr_phenol_noOrthoHbond', 'fr_phos_acid', 
        'fr_phos_ester', 'fr_piperdine', 'fr_piperzine', 'fr_priamide', 'fr_prisulfonamd', 
        'fr_pyridine', 'fr_quatN', 'fr_sulfide', 'fr_sulfonamd', 'fr_sulfone', 
        'fr_term_acetylene', 'fr_tetrazole', 'fr_thiazole', 'fr_thiocyan', 'fr_thiophene', 
        'fr_unbrch_alkane', 'fr_urea', 'qed']
    return chosen_descriptors

rdkit_desc_calculator = MolecularDescriptorCalculator(get_chosen_descriptors())


# --- Data Scaling Class ---
class scaler:
    def __init__(self, log=False):
        self.log = log
        self.offset = None
        self.scaler = None

    def fit(self, y):
        self.offset = np.min([np.min(y), 0.0])
        y = y.reshape(-1, 1) - self.offset
        if self.log:
            y = np.log10(y + 1.0)
        self.scaler = preprocessing.StandardScaler().fit(y)

    def transform(self, y):
        y = y.reshape(-1, 1) - self.offset
        if self.log:
            y = np.log10(y + 1.0)
        return self.scaler.transform(y)

    def inverse_transform(self, y_scale):
        y = self.scaler.inverse_transform(y_scale.reshape(-1, 1))
        if self.log:
            y = 10.0**y - 1.0
        return y + self.offset


# --- Feature Calculation Functions ---

def rdkit_feat(mols):
    """Calculates a chosen set of RDKit 2D descriptors."""
    ft_list = [rdkit_desc_calculator.CalcDescriptors(mol) if mol else [0]*len(get_chosen_descriptors()) for mol in mols]
    return np.array(ft_list, dtype=np.float32), get_chosen_descriptors()

def mod_feat(mols):
    """Calculates Mordred 2D descriptors."""
    valid_mols = [m if m else Chem.MolFromSmiles('') for m in mols]
    df = mod_calc.pandas(valid_mols, nproc=10)
    return np.nan_to_num(df.to_numpy().astype(np.float32)), list(df.columns)

def morgan_fp(mols):
    """Generates Morgan fingerprints (radius 2, 2048 bits)."""
    fp_list = [fpgen.GetFingerprint(mol).ToList() if mol else [0]*2048 for mol in mols]
    names = [f"morgan_{i}" for i in range(2048)]
    return np.array(fp_list, dtype=np.int8), names

def maccs_fp(mols):
    """Generates MACCS keys (167 bits)."""
    fp_list = [MACCSkeys.GenMACCSKeys(mol).ToList() if mol else [0]*167 for mol in mols]
    names = [f"maccs_{i}" for i in range(167)]
    return np.array(fp_list, dtype=np.int8), names

def avalon_fp(mols):
    """Generates Avalon fingerprints (1024 bits)."""
    fp_list = [GetAvalonCountFP(mol, nBits=1024).ToList() if mol else [0]*1024 for mol in mols]
    names = [f"avalon_{i}" for i in range(1024)]
    return np.array(fp_list, dtype=np.int8), names

def erg_fp(mols):
    """Generates Extended Reduced Graph fingerprints (315 bits)."""
    fp_list = [list(rdReducedGraphs.GetErGFingerprint(mol)) if mol else [0]*315 for mol in mols]
    names = [f"erg_{i}" for i in range(315)]
    return np.array(fp_list, dtype=np.float32), names

def atompairs_fp(mols):
    """Generates AtomPairs fingerprints as a bit vector (2048 bits)."""
    fp_list = [list(Pairs.GetAtomPairFingerprintAsBitVect(mol).ToList()) if mol else [0]*2048 for mol in mols]
    names = [f"atompairs_{i}" for i in range(2048)]
    return np.array(fp_list, dtype=np.int8), names

# --- Functions using CDK_pywrapper ---

def _cdk_fp_helper(mols, fp_type, size, dtype=np.int8, prefix=None):
    calculated_fps = []
    try:
        cdk_calculator = CDK(fingerprint=fp_type, ignore_3D=True)
        calculated_fps = cdk_calculator.calculate(mols, njobs=10, show_banner=False)
    except Exception as e:
        print(f"An error occurred with CDK_pywrapper for {fp_type.name}: {e}")
        calculated_fps = np.zeros((len(mols), size), dtype=dtype)
    if prefix is None:
        prefix = fp_type.name.lower()
    names = [f"{prefix}_{i}" for i in range(size)]
    return np.array(calculated_fps, dtype=dtype), names

# --- CDK_pywrapper Functions (Updated with correct FPType enums) ---

def cdk_fp(smiles_list):
    return _cdk_fp_helper(smiles_list, FPType.FP, 1024, prefix="cdk")

def cdk_extended_fp(smiles_list):
    return _cdk_fp_helper(smiles_list, FPType.ExtFP, 1024, prefix="cdk_extended")
    
def estate_fp(smiles_list):
    return _cdk_fp_helper(smiles_list, FPType.EStateFP, 79, prefix="estate")

def cdk_graphonly_fp(smiles_list):
    return _cdk_fp_helper(smiles_list, FPType.GraphFP, 1024, prefix="cdk_graphonly")

def maccs_fp(smiles_list):
    return _cdk_fp_helper(smiles_list, FPType.MACCSFP, 166, prefix="maccs")

def pubchem_fp(smiles_list):
    return _cdk_fp_helper(smiles_list, FPType.PubchemFP, 881, prefix="pubchem")

def substructure_fp(smiles_list):
    return _cdk_fp_helper(smiles_list, FPType.SubFP, 307, prefix="substructure")

def klekota_roth_fp(smiles_list):
    return _cdk_fp_helper(smiles_list, FPType.KRFP, 4860, prefix="klekota_roth")

def ap2d_fp(smiles_list):
    return _cdk_fp_helper(smiles_list, FPType.AP2DFP, 780, dtype=np.int32, prefix="ap2d")

def hybrid_fp(smiles_list):
    return _cdk_fp_helper(smiles_list, FPType.HybridFP, 1024, prefix="hybrid")
    
def lingo_fp(smiles_list):
    return _cdk_fp_helper(smiles_list, FPType.LingoFP, 1024, prefix="lingo")

def sp_fp(smiles_list):
    return _cdk_fp_helper(smiles_list, FPType.SPFP, 79, prefix="sp")

def sig_fp(smiles_list):
    return _cdk_fp_helper(smiles_list, FPType.SigFP, 1024, prefix="sig")

def circ_fp(smiles_list):
    return _cdk_fp_helper(smiles_list, FPType.CircFP, 2048, prefix="circ")

FEATURE_MAP = {
    "mordred": mod_feat,
    "rdkit": rdkit_feat,
    "morgan": morgan_fp,
    "maccs": maccs_fp,
    "avalon": avalon_fp,
    "erg": erg_fp,
    "atompairs": atompairs_fp,
    "cdk": cdk_fp,
    "cdk_extended": cdk_extended_fp,
    "cdk_graphonly": cdk_graphonly_fp,
    "estate": estate_fp,
    "klekota_roth": klekota_roth_fp,
    "pubchem": pubchem_fp,
    "substructure": substructure_fp
}

def datasett(train_df, test_df=None, feat_list=[], return_tensors=False):
    """
    Generates molecular features for training and (optionally) testing sets.
    Calculates each unique SMILES only once, then expands results to match
    the original order and multiplicity in the input dataframes.
    Returns features and feature names.
    """
    print("Generating features...")

    train_smiles = train_df['Drug'].tolist()
    test_smiles = test_df['Drug'].tolist() if test_df is not None else []

    # Build combined unique SMILES preserving first-seen order so features are computed once
    combined_smiles = train_smiles + test_smiles
    seen = {}
    unique_smiles = []
    combined_index_map = []  # maps each entry in combined_smiles to index in unique_smiles
    print(len(combined_smiles))
    for smi in combined_smiles:
        if smi not in seen:
            seen[smi] = len(unique_smiles)
            unique_smiles.append(smi)
        combined_index_map.append(seen[smi])
    combined_index_map = np.array(combined_index_map, dtype=np.int64)
    print(f"Unique SMILES count: {len(unique_smiles)}")

    # Split combined index map into train/test maps
    n_train = len(train_smiles)
    train_map = combined_index_map[:n_train]
    test_map = combined_index_map[n_train:] if test_smiles else None

    # Parse unique SMILES to RDKit mols once
    unique_mols = [Chem.MolFromSmiles(smi) for smi in tqdm(unique_smiles, desc="Parsing unique SMILES")]

    features_train = []
    features_test = []
    feature_names = []

    for feature_name in tqdm(feat_list, desc="Calculating features"):
        if feature_name not in FEATURE_MAP:
            print(f"Warning: Feature '{feature_name}' not recognized. Skipping.")
            continue

        func = FEATURE_MAP[feature_name]

        # Compute features on the unique set
        unique_feat, names = func(unique_mols)  # rows correspond to unique_smiles order

        # Expand back to full train/test lists using index maps
        try:
            full_train_feat = unique_feat[train_map]
        except Exception:
            # In case func expects SMILES strings rather than RDKit Mol objects, try passing SMILES
            unique_feat_alt, names = func(unique_smiles)
            unique_feat = unique_feat_alt
            full_train_feat = unique_feat[train_map]

        features_train.append(full_train_feat)
        feature_names.extend(names)

        if test_smiles:
            full_test_feat = unique_feat[test_map] if test_map is not None else None
            features_test.append(full_test_feat)

    if not features_train:
        raise ValueError("No valid features were generated. Check your 'feat_list'.")

    train_features = np.concatenate(features_train, axis=1)

    if test_smiles and features_test:
        test_features = np.concatenate(features_test, axis=1)
        print(f"Final feature shape - Train: {train_features.shape}, Test: {test_features.shape}")
    else:
        test_features = None
        print(f"Final feature shape - Train: {train_features.shape}")

    if return_tensors:
        train_features = torch.tensor(train_features, dtype=torch.float32)
        if test_features is not None:
            test_features = torch.tensor(test_features, dtype=torch.float32)

    if test_features is not None:
        return train_features, test_features, feature_names
    else:
        return train_features, feature_names
