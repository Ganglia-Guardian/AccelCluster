function [ Library ] = runClusterLibrary( idx2, totalMatrix , D)
%CLUSTERLIBRARY - This function builds the Matching library.
%
%   Inputs:
%          idx2 - clusters vector from Affinity propagation.
%          totalMatrix - original data matrix that was clustered
%          D - Square similarity matrix. Since it was already calculated.
%              This way the same distance is used without any changes within
%              this file.
%
%   Outputs:
%          Cluster Library - matlab structure with clusters, eps, exemplars and
%          distortion.

% version 2.0 - added std to the library - Nov 2017


%% Building LIbrary. The original one. Do this only once!
Library.exemplars = totalMatrix(unique(idx2),:);
Library.exemplarsIdx = unique(idx2);

%% Rebuilding the similarit matrix to be simetric
D = tril(D) + (tril(D,-1))';
D(1:size(D,1)+1:end) = 0;

%%
for i=1:length(unique(idx2))
    tmp = find(idx2==Library.exemplarsIdx(i,1));
    Library.clusters{1,i} = totalMatrix(tmp,:);
    Library.clustersIdx{1,i} = tmp;
    Library.ni{1,i} = size(Library.clusters{1,i},1);
    
    % obtaining distortion
    exemplar = Library.exemplarsIdx(i,:);
    % calculate element cluster distances in relation to exemplar
    dist = abs(D(exemplar,(Library.clustersIdx{1,i})'));
    Library.distortion{1,i} = dist';
    Library.eps{1,i} = max(dist);
    Library.std{1,i} = std(Library.clusters{1,i});
    
end


end

