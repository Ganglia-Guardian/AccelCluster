function [importedcsv] = CamProcessJT(importedcsv,camlist) 
%camlist is the list of cam files to be processed in an array with columns
%(ex .[1 2 3])

    % converts metadata timestamps recorded in bonsai from point grey camera into seconds
    %
    % input:     timeStamps: metadata timestamps recorded in bonsai
    % output:    times: seconds, normalized such that first time is 0
    
for m=1:length(camlist)
   
    camdata=importedcsv(camlist(1,m)).csv;
    timeStamps = camdata(:,1);
    
    timeStamps(isnan(timeStamps(:,1)))=0;    
    % extract first cycle (first 7 bits)
    cycle1 = bitshift(timeStamps, -25);

    % extract second cycle (following 13 bits)
    cycle2 = bitand(bitshift(timeStamps, -12), 8191) / 8000; % 8191 masks all but but last 13 bits
    
    % account for overflows in counter
    timestampDecoded = cycle1 + cycle2;
    overflows = [0; diff(timestampDecoded) < 0];
    timestampDecoded = timestampDecoded + (cumsum(overflows) * 128);
    
    % offset such that first time is zero
    timestampDecoded = timestampDecoded - min(timestampDecoded);
    importedcsv(camlist(1,m)).decodedcamtime=timestampDecoded;
    
    %
    
end



 