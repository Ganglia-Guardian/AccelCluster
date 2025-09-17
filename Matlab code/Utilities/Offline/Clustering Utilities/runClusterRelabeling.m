
function [ idxClusterTotal ] = runClusterRelabeling( idxCluster,originalIdxSize,I )
%RUNCLUSTERRELABELING This function relabels clusters obtained from affinity
% propagation. 
%
%       Input Variables:
%       idxCluster -> Clustering result from apcluster or apclusterSparse.
%                     Outlier, should thet exist should have negative
%                     cluster numbers.
%
%       originalIdxSize -> Size of matrix used in matrix similarity
%
%       I -> Vector with blocks below  below trhershold size
%
%
%
% (C) Vitor B. Paix?o, 2017
%     Champalimaud Research


indLabelsTotal = unique(idxCluster);
idxClusterTotal_original = idxCluster;
n=1;
for i=1:max(numel(unique(idxCluster)))
    indexTotal = find(idxClusterTotal_original==indLabelsTotal(i));
    % to keep outliers with the same label
    if indLabelsTotal(i)>=0
        idxClusterTotal_original(indexTotal) = n;
        n=n+1;
    else
        idxClusterTotal_original(indexTotal) = indLabelsTotal(i);
    end
end                                                                                                                      

tempCluster = ones(originalIdxSize,1)*(100); % 100 are the windows below trhershold size, -100 the outliers
tempCluster(I,1) = idxClusterTotal_original;
idxClusterTotal = tempCluster;


end