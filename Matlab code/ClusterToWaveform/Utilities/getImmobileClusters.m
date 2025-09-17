function imm_clusters = getImmobileClusters(Library)
    imm_clusters = find(Library.exemplars(:, 30) == 0);
end
