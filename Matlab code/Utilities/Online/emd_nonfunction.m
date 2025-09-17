function num=emd(pairedextractedacced,fileid)
N = size(totalMatrix,1);
Dsim = zeros(N,N);
threshNR=Clusters.threshNR;
distPower = size(threshNR,2);



%(EMD distance squared) %threshNR (when feature is start/stop (11,11,6,2)). Instruction data?, totalMatrix(matrix of all the rows (subjects) columns (histogram features columns)
    idx2 = cumsum(cell2mat(threshNR));
    idx1 = [1 idx2(1:end-1)+1];   
    
    tic
    for pp=1:N
        for qq = 1:pp
         Dsim(pp,qq) = -(emd(totalMatrix(pp,:),totalMatrix(qq,:),[idx1' idx2']).^2);
         if pp~=qq
             Dsim(qq,pp) = Dsim(pp,qq);
         end
        end
    end
    simtime = toc;
    fprintf(1,'Similarity Matrix time: %5.2d seconds.\n', simtime);
    


if degen==100
    D = Dsim;
    Dsim = Dsim + 1E4 .* triu(ones(N,N));
else
    D = Dsim;
end
