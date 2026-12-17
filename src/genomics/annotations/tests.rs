use super::*;

fn bed(text: &str) -> Result<GeneAnnotations> {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("genes.bed");
    std::fs::write(&path, text).unwrap();
    read_bed_annotations(path.to_str().unwrap(), None, 1000)
}

#[test]
fn bed_genes_have_1_based_tss_and_a_header_is_skipped() {
    let genes = bed("chrom\tstart\tend\tname\n1\t99\t200\tA\tA\t+\n1\t99\t200\tB\tB\t-\n")
        .unwrap()
        .genes;
    assert_eq!(genes.len(), 2);
    // 0-based start 99 is base 100; the end 200 is the last base
    assert_eq!((genes[0].tss, genes[1].tss), (100, 200));
    // column names after a track line are a header too
    let genes = bed("track name=x\n#comment\nchrom\tstart\tend\tname\n1\t0\t10\tA\n")
        .unwrap()
        .genes;
    assert_eq!(genes[0].tss, 1);
}

#[test]
fn a_bed_row_with_bad_coordinates_is_an_error() {
    let err = bed("1\t0\t10\tA\n1\tx\t10\tB\n").unwrap_err();
    assert!(format!("{err:#}").contains("1\tx\t10\tB"), "{err:#}");
}

#[test]
fn a_cis_window_saturates_and_keeps_to_the_genes_chromosome() {
    let genes = GeneAnnotations {
        genes: vec![Gene {
            gene_id: None,
            gene_name: None,
            chromosome: "chr2".into(),
            tss: 1_000,
        }],
        cis_window: u64::MAX - 10,
    };
    assert_eq!(genes.cis_region(0), (0, u64::MAX));
    let chromosomes: Vec<Box<str>> = vec!["1".into(), "2".into(), "2".into()];
    assert_eq!(genes.cis_snp_indices(0, &[5, 6, 7], &chromosomes), [1, 2]);
}

fn gtf(text: &str) -> Result<GeneAnnotations> {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("genes.gtf");
    std::fs::write(&path, text).unwrap();
    read_gtf(path.to_str().unwrap(), Some("1"), None, None, 1000)
}

#[test]
fn gtf_genes_are_its_gene_rows_once_each_with_the_tss_by_strand() {
    let genes = gtf(concat!(
        "#!a comment\n",
        "chr1\tS\tgene\t900\t2000\t.\t+\t.\tgene_id \"GENE1.7\"; gene_name \"SYM:1 b\";\n",
        "chr1\tS\tCDS\t1000\t1008\t.\t+\t0\tgene_id \"GENE1.7\"; transcript_id \"TX1.2\";\n",
        "chr1\tS\tgene\t900\t2000\t.\t+\t.\tgene_id \"GENE1.8\";\n",
        "chr1\tS\tgene\t100\t200\t.\t-\t.\tgene_id=GENE2.1\n",
        "chr2\tS\tgene\t100\t200\t.\t+\t.\tgene_id \"GENE3.1\";\n",
        "chr1\tS\tgene\t300\t400\t.\t+\t.\tnote \"no id\";\n",
    ))
    .unwrap()
    .genes;
    let got: Vec<_> = (genes.iter())
        .map(|g| (g.gene_id.as_deref(), g.gene_name.as_deref(), g.tss))
        .collect();
    let want = [
        (Some("GENE1"), Some("SYM:1 b"), 900),
        (Some("GENE2"), None, 200),
        (None, None, 300),
    ];
    assert_eq!(got, want);
}

#[test]
fn a_gtf_row_with_bad_coordinates_is_an_error() {
    let err = gtf("chr1\tS\texon\tx\t2000\t.\t+\t.\tgene_id \"GENE1\";\n").unwrap_err();
    assert!(format!("{err:#}").contains("exon\tx\t2000"), "{err:#}");
}
