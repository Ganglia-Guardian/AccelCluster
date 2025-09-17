function [extractedcsvacced]=AccCounter(extractedcsv)

tic
for i=1:sum(~cellfun(@isempty,{extractedcsv.name})) %number of non-empty cells in extractedcsv.name file

rawcounter=extractedcsv(i).motioncounter;
diffcounts=diff(rawcounter);
scaleddiffcounts=(diffcounts<=0)*128;
extractedcsv(i).correcteddiff=scaleddiffcounts+diffcounts;
extractedcsv(i).countloss=sum(extractedcsv(i).correcteddiff(extractedcsv(i).correcteddiff>1));
extractedcsv(i).maxpossiblecount=sum(extractedcsv(i).correcteddiff)+1 ;
extractedcsv(i).percentloss=extractedcsv(i).countloss/extractedcsv(i).maxpossiblecount*100;

extractedcsv(i).trunccorrecteddiff=extractedcsv(i).correcteddiff(11:end); %skipp first 10 points since there are frequent abrupt drastic loss.
extractedcsv(i).likelycountloss=sum(extractedcsv(i).trunccorrecteddiff(extractedcsv(i).trunccorrecteddiff>1));
extractedcsv(i).likelymaxpossiblecount=sum(extractedcsv(i).trunccorrecteddiff)+1 ;
extractedcsv(i).likelypercentloss=extractedcsv(i).likelycountloss/extractedcsv(i).likelymaxpossiblecount*100;
i
end
toc

extractedcsvacced=extractedcsv;

file = pwd;
[filepath,name,ext] = fileparts(file)
name(~ismember(name,['A':'Z' 'a':'z' '0':'9'])) = '';  %# Remove characters using ismember
addedname='accchecked';
fullname=strcat(name,addedname);
save(fullname,'extractedcsv');
savedext='.mat';
savedname=strcat(fullname,savedext);
load(savedname)