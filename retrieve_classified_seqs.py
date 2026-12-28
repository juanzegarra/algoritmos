import gzip
from Bio import SeqIO

cl_path = "/home/juanzegarra71/algoritmos/rt/6mer_remade/mgv_class/classification_results.tsv"
fasta_path = "/home/juanzegarra71/algoritmos/rt/mgy_clusters/mgy_clusters.fa.gz"

classified_ids = set()

with open(cl_path, "r") as cl:
    next(cl)  # Skip header line
    for line in cl:
        parts = line.strip().split("\t")
        if len(parts) < 3:
            continue
        seq_id, logit, classification = parts[0], parts[1], parts[2]
        if int(classification) == 1:
            classified_ids.add(seq_id)

print(f"Total classified sequences: {len(classified_ids)}")

written = 0
with gzip.open(fasta_path, "rt") as fasta, open(
    "positive_sequences_mgy.fasta", "w"
) as fout:
    print("Filtering fasta file...")
    for seq in SeqIO.parse(fasta, "fasta"):
        if seq.id in classified_ids:
            SeqIO.write(seq, fout, "fasta")
            written += 1

print(f"{written} sequences written to positive_sequences_mgy.fasta")
