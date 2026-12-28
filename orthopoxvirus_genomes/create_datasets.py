from Bio.Seq import Seq
import pandas as pd
from Bio import SeqIO

annotation_tsv = "/home/juanzegarra/mestrado_biodados/algoritmos_disciplina/orthopoxvirus_genomes/orthopox_cluster_representative_labels.tsv"
fasta_file = "clustered_concat_orthopox_genomes_rep_seq.fasta"
groups = ["true_positives", "true_negatives", "low_evidence_positives", "low_evidence_negatives", "excluded"]

def sep_annotation_file(annotation_tsv):

    df = pd.read_csv(annotation_tsv, sep= "\t", header=True)

    true_positives = []
    true_negatives = []
    excluded = []
    low_evidence_positives = []
    low_evidence_negatives = []

    # Separate entries into different datasets for annotation
    for entry in df.itertuples():

        if entry[6] == "yes":
            if entry[3] == 1:
                true_positives.append(entry)
            else:
                true_negatives.append(entry)

        elif entry[6] == "exclude_primary" or entry[6] == "yes_with_strain_flag":
            excluded.append(entry)

        elif entry[6] == "yes_with_evidence_flag":

            if entry[3] == 1:
                low_evidence_positives.append(entry)
            else:
                low_evidence_negatives.append(entry)
    return [true_positives, true_negatives, low_evidence_positives, low_evidence_negatives, excluded]

# Filter sequences from file based on ids from each group
def filter_sequences(type:list, fasta_file, outfile):

    seq_iter = SeqIO.parse(fasta_file, "fasta")
    seqs = []
    with open(outfile, "w") as fout:
        for seq in seq_iter:
            for toup in type:
                if toup[0] == seq.id:
                    seqs.append(seq)
        SeqIO.write(seqs, fout, "fasta")

def write_annotation(rows : list, outfile):
    with open(outfile, "w") as f:
        for row in rows:
            f.write(f"{"\t".join(row)}\n")

def main():
    filtered = sep_annotation_file(annotation_tsv)
    group_dict = dict(zip(groups, filtered))

    for key, value in group_dict:
        filter_sequences(value, fasta_file, outfile=f"{key}_orthopox.fasta")
        write_annotation(group_dict[key], f"{key}_annotation.tsv")

if __name__ == "main":
    main()
