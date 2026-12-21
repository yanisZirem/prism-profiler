"""Built-in list of common endogenous metabolites (name, neutral formula).

A trailing '+' marks a permanent cation (observed as [M]+). Names sharing a
formula are isomers and are reported together. Extend it from the app with a
custom CSV (columns: name, formula).
"""

_RAW = """
Amino acids|Glycine C2H5NO2;Alanine C3H7NO2;Sarcosine C3H7NO2;Serine C3H7NO3;Proline C5H9NO2;Valine C5H11NO2;Betaine C5H11NO2;Threonine C4H9NO3;Homoserine C4H9NO3;Cysteine C3H7NO2S;Leucine C6H13NO2;Isoleucine C6H13NO2;Asparagine C4H8N2O3;Aspartic acid C4H7NO4;Glutamine C5H10N2O3;Lysine C6H14N2O2;Glutamic acid C5H9NO4;Methionine C5H11NO2S;Histidine C6H9N3O2;Phenylalanine C9H11NO2;Arginine C6H14N4O2;Tyrosine C9H11NO3;Tryptophan C11H12N2O2;Cystine C6H12N2O4S2
Amino acid derivatives|Hydroxyproline C5H9NO3;Ornithine C5H12N2O2;Citrulline C6H13N3O3;Creatine C4H9N3O2;Creatinine C4H7N3O;Phosphocreatine C4H10N3O5P;Taurine C2H7NO3S;Hypotaurine C2H7NO2S;GABA C4H9NO2;Kynurenine C10H12N2O3;Kynurenic acid C10H7NO3;Serotonin C10H12N2O;Dopamine C8H11NO2;DOPA C9H11NO4;N-Acetylaspartic acid C6H9NO5;N-Acetylglutamic acid C7H11NO5;Pyroglutamic acid C5H7NO3;S-Adenosylmethionine C15H22N6O5S+;S-Adenosylhomocysteine C14H20N6O5S;Asymmetric dimethylarginine C8H18N4O2;Homocysteine C4H9NO2S
Polyamines and amines|Putrescine C4H12N2;Cadaverine C5H14N2;Spermidine C7H19N3;Spermine C10H26N4;Histamine C5H9N3;Ethanolamine C2H7NO;Phosphoethanolamine C2H8NO4P;Choline C5H14NO+;Phosphocholine C5H15NO4P+;Acetylcholine C7H16NO2+;Glycerophosphocholine C8H20NO6P;Trimethylamine N-oxide C3H9NO
Acylcarnitines|Carnitine C7H15NO3;Acetylcarnitine C9H17NO4;Propionylcarnitine C10H19NO4;Butyrylcarnitine C11H21NO4;Isovalerylcarnitine C12H23NO4;Hexanoylcarnitine C13H25NO4;Octanoylcarnitine C15H29NO4;Decanoylcarnitine C17H33NO4;Lauroylcarnitine C19H37NO4;Myristoylcarnitine C21H41NO4;Palmitoylcarnitine C23H45NO4;Oleoylcarnitine C25H47NO4;Stearoylcarnitine C25H49NO4
Glutathione and redox|Glutathione C10H17N3O6S;Glutathione disulfide C20H32N6O12S2;Ascorbic acid C6H8O6;Cysteinylglycine C5H10N2O3S;gamma-Glutamylcysteine C8H14N2O5S
Energy and nucleotides|AMP C10H14N5O7P;ADP C10H15N5O10P2;ATP C10H16N5O13P3;GMP C10H14N5O8P;GDP C10H15N5O11P2;GTP C10H16N5O14P3;IMP C10H13N4O8P;UMP C9H13N2O9P;UDP C9H14N2O12P2;UTP C9H15N2O15P3;CMP C9H14N3O8P;CDP C9H15N3O11P2;cAMP C10H12N5O6P;NAD+ C21H28N7O14P2+;NADH C21H29N7O14P2;NADP+ C21H29N7O17P3+;NADPH C21H30N7O17P3;FAD C27H33N9O15P2;Coenzyme A C21H36N7O16P3S;Acetyl-CoA C23H38N7O17P3S;UDP-glucose C15H24N2O17P2;UDP-N-acetylglucosamine C17H27N3O17P2
Nucleosides and bases|Adenine C5H5N5;Guanine C5H5N5O;Hypoxanthine C5H4N4O;Xanthine C5H4N4O2;Uric acid C5H4N4O3;Uracil C4H4N2O2;Cytosine C4H5N3O;Thymine C5H6N2O2;Adenosine C10H13N5O4;Guanosine C10H13N5O5;Inosine C10H12N4O5;Uridine C9H12N2O6;Cytidine C9H13N3O5;Thymidine C10H14N2O5;Pseudouridine C9H12N2O6;Methylthioadenosine C11H15N5O3S;Allantoin C4H6N4O3;Orotic acid C5H4N2O4
Carbohydrates|Glucose / hexose C6H12O6;Ribose / pentose C5H10O5;Glucose 6-phosphate / hexose phosphate C6H13O9P;Fructose 1,6-bisphosphate C6H14O12P2;Ribose 5-phosphate / pentose phosphate C5H11O8P;N-Acetylglucosamine C8H15NO6;N-Acetylneuraminic acid C11H19NO9;Sorbitol C6H14O6;Inositol C6H12O6;Sucrose / disaccharide C12H22O11;Glucuronic acid C6H10O7;Sedoheptulose 7-phosphate C7H15O10P
Glycolysis and TCA|Pyruvic acid C3H4O3;Lactic acid C3H6O3;Glyceraldehyde 3-phosphate C3H7O6P;Glycerol 3-phosphate C3H9O6P;3-Phosphoglyceric acid C3H7O7P;Phosphoenolpyruvic acid C3H5O6P;Citric acid / Isocitric acid C6H8O7;cis-Aconitic acid C6H6O6;alpha-Ketoglutaric acid C5H6O5;Succinic acid C4H6O4;Fumaric acid C4H4O4;Malic acid C4H6O5;Oxaloacetic acid C4H4O5;2-Hydroxyglutaric acid C5H8O5;Itaconic acid C5H6O4;3-Hydroxybutyric acid C4H8O3
Organic acids|Hippuric acid C9H9NO3;Quinolinic acid C7H5NO4;Nicotinic acid C6H5NO2;Indole-3-acetic acid C10H9NO2;Indoxyl sulfate C8H7NO4S;p-Cresol sulfate C7H8O4S;Methylmalonic acid C4H6O4;Glutaric acid C5H8O4;Adipic acid C6H10O4
Vitamins and cofactors|Nicotinamide C6H6N2O;Riboflavin C17H20N4O6;Pantothenic acid C9H17NO5;Pyridoxal C8H9NO3;Pyridoxal phosphate C8H10NO6P;Thiamine C12H17N4OS+;Folic acid C19H19N7O6;Biotin C10H16N2O3S
Bile acids and steroids|Cholesterol C27H46O;Cholesterol sulfate C27H46O4S;Cholic acid C24H40O5;Chenodeoxycholic / Deoxycholic acid C24H40O4;Glycocholic acid C26H43NO6;Taurocholic acid C26H45NO7S;Cortisol C21H30O5;Testosterone C19H28O2;Estradiol C18H24O2;Progesterone C21H30O2;Dehydroepiandrosterone sulfate C19H28O5S
Eicosanoids and lipid mediators|Arachidonic acid C20H32O2;Prostaglandin E2 / D2 C20H32O5;Leukotriene B4 C20H32O4;HETE C20H32O3;Sphingosine C18H37NO2;Sphingosine 1-phosphate C18H38NO5P;Docosahexaenoic acid C22H32O2
"""


def builtin_metabolites():
    """[(name, formula, category)]"""
    out = []
    for line in _RAW.strip().splitlines():
        category, body = line.split("|", 1)
        for item in body.split(";"):
            name, formula = item.strip().rsplit(" ", 1)
            out.append((name, formula, category))
    return out
