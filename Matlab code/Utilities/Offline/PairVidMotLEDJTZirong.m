function [motcamledpairedstruct] = PairVidMotLEDJTZirong(extractedcsv, importedcsv, pairlist)
% acc files on first column of array. cam files on second column of array.
% led files on third column of array.
% Order according to importedcsv

% pairlist=[1 3;2 4]
% pairlist=[1, 2] - as of Feb11th19

for i=1:length(pairlist(:,1))
    extractedcsv(i).vidname=importedcsv(pairlist(i,2)).name;
    extractedcsv(i).decodedcamtimestamp=importedcsv(pairlist(i,2)).decodedcamtime;
    camframecounter=importedcsv(pairlist(i,2)).csv;
    extractedcsv(i).camtimestamp=importedcsv(pairlist(i,2)).csv(:,1);
    extractedcsv(i).camframecounter=importedcsv(pairlist(i,2)).csv(:,2);
    
end

motcamledpairedstruct=extractedcsv;