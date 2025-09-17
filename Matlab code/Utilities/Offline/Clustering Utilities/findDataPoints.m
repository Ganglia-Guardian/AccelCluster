function [ dataPointsClusters ] = findDataPoints( method, clusters, lenghtSignal, winVectors)
%FINDDATAPOINTS This function transforms cluster windows back to degenerate 
%          datapoints
%
%
%      winVectors is (idx)

switch(method)
    case('changepoints')
        temp = zeros(1,lenghtSignal);
        for nn=1:size(clusters,1)
            tempidxC = find(clusters==nn);
            for pp=1:length(tempidxC)
                temp(1,winVectors{tempidxC(pp,1)})=nn;
            end
        end
        dataPointsClusters = temp';
        
    otherwise
        binSize = size(winVectors,2);
        
        temp = ones(1,lenghtSignal);
        temp = temp(winVectors);
        temp = temp .* repmat(clusters,1,binSize);
        temp = temp';
        temp = temp(:);
        dataPointsClusters = zeros(1,lenghtSignal).*(100);
        dataPointsClusters(1,1:size(temp,1)) = temp;
end


end

