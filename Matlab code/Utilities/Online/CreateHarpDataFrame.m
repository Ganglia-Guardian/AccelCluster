function [HarpDataFrame] = CreateHarpDataFrame(AddressRegister, Data, DataType, Operation, Timestamp)
% CREATEHARPDATAFRAME Creates a Data Frame according to Harp prototol.
%
%   CreateHarpDataFrame(AddressRegister, Data, DataType, Operation, Timestamp)
%
%   DataType = 'U8', 'U16', 'U32', 'U64', 'Float', 'S8', 'S16', 'S32', 'S64'
%   Operation = 'Read', 'Write', 'Event'

%% Prepare data
switch nargin
    case 0
        AddressRegister = 32;
        Data = 1;
        DataType = 'U8';
        Operation = 'Write';
    case 1
        Data = 1;
        DataType = 'U8';
        Operation = 'Write';
    case 2
        DataType = 'U8';
        Operation = 'Write';
    case 3
        Operation = 'Write';        
    case 4
    case 5
    case 6
        error('Too many inputs.');
end

switch Operation
    case 'Read'
        cmd = uint8(1);
    case 'Write'
        cmd = uint8(2);
    case 'Event'
        cmd = uint8(3);
    otherwise
            error('"Operation" input is not valid.');
end

[dummy, data_length] = size(Data);

switch DataType
    case 'U8'
        Data = uint8(Data);
        type_length = 1;
        type = 1;
    case 'S8'
        Data = int8(Data);
        type_length = 1;
        type = 129;
    case 'U16'
        Data = uint16(Data);
        type_length = 2;
        type = 2;
    case 'S16'
        Data = int16(Data);
        type_length = 2;
        type = 130;
    case 'U32'
        Data = uint32(Data);
        type_length = 4;
        type = 4;
    case 'S32'
        Data = int32(Data);
        type_length = 4;
        type = 132;
    case 'U64'
        Data = uint64(Data);
        type_length = 8;
        type = 8;
    case 'S64'
        Data = int64(Data);
        type_length = 8;
        type = 136;
    case 'Float'
        Data = single(Data);
        type_length = 4;
        type = 68;
    otherwise
            error('"DataType" input is not valid.');
end

if nargin == 5
    length = 4 + data_length * type_length + 6;
    type = type + 16;
else
    length = 4 + data_length * type_length;
end

%% Start DataFrame
DataFrame = zeros(1, length + 2, 'uint8');
DataFrame(1,1) = cmd;
DataFrame(1,2) = length;
DataFrame(1,3) = AddressRegister;
DataFrame(1,4) = 255;
DataFrame(1,5) = type;

%% Add Timestamp (if used)
data_index = 6;

if nargin == 5
    data_index = data_index + 6;
    
    timestamp_second_byte_array = typecast(uint32(floor(Timestamp)),'uint8');
    DataFrame(1,6) = timestamp_second_byte_array(1,1);
    DataFrame(1,7) = timestamp_second_byte_array(1,2);
    DataFrame(1,8) = timestamp_second_byte_array(1,3);
    DataFrame(1,9) = timestamp_second_byte_array(1,4);
    
    timestamp_usecond_byte_array = typecast(uint16(rem(Timestamp,1) * 1000000 / 32),'uint8');
    DataFrame(1,10) = timestamp_usecond_byte_array(1,1);
    DataFrame(1,11) = timestamp_usecond_byte_array(1,2);
end

%% Add Data
for i = 1:data_length
   switch DataType
    case 'U8'
        DataFrame(1,data_index + 1*(i-1)) = typecast(uint8(Data(1,i)),'uint8');
    case 'S8'
        DataFrame(1,data_index + 1*(i-1)) = typecast(int8(Data(1,i)),'uint8');
    case 'U16'
        array = typecast(uint16(Data(1,i)),'uint8');
        DataFrame(1,data_index + 2*(i-1) + 0) = array(1,1);
        DataFrame(1,data_index + 2*(i-1) + 1) = array(1,2);
    case 'S16'
        array = typecast(int16(Data(1,i)),'uint8');
        DataFrame(1,data_index + 2*(i-1) + 0) = array(1,1);
        DataFrame(1,data_index + 2*(i-1) + 1) = array(1,2);
    case 'U32'
        array = typecast(uint32(Data(1,i)),'uint8');
        DataFrame(1,data_index + 4*(i-1) + 0) = array(1,1);
        DataFrame(1,data_index + 4*(i-1) + 1) = array(1,2);
        DataFrame(1,data_index + 4*(i-1) + 2) = array(1,3);
        DataFrame(1,data_index + 4*(i-1) + 3) = array(1,4);
    case 'S32'
        array = typecast(int32(Data(1,i)),'uint8');
        DataFrame(1,data_index + 4*(i-1) + 0) = array(1,1);
        DataFrame(1,data_index + 4*(i-1) + 1) = array(1,2);
        DataFrame(1,data_index + 4*(i-1) + 2) = array(1,3);
        DataFrame(1,data_index + 4*(i-1) + 3) = array(1,4);
    case 'U64'
        array = typecast(uint64(Data(1,i)),'uint8');
        DataFrame(1,data_index + 8*(i-1) + 0) = array(1,1);
        DataFrame(1,data_index + 8*(i-1) + 1) = array(1,2);
        DataFrame(1,data_index + 8*(i-1) + 2) = array(1,3);
        DataFrame(1,data_index + 8*(i-1) + 3) = array(1,4);
        DataFrame(1,data_index + 8*(i-1) + 0) = array(1,5);
        DataFrame(1,data_index + 8*(i-1) + 1) = array(1,6);
        DataFrame(1,data_index + 8*(i-1) + 2) = array(1,7);
        DataFrame(1,data_index + 8*(i-1) + 3) = array(1,8);
    case 'S64'
        array = typecast(int64(Data(1,i)),'uint8');
        DataFrame(1,data_index + 8*(i-1) + 0) = array(1,1);
        DataFrame(1,data_index + 8*(i-1) + 1) = array(1,2);
        DataFrame(1,data_index + 8*(i-1) + 2) = array(1,3);
        DataFrame(1,data_index + 8*(i-1) + 3) = array(1,4);
        DataFrame(1,data_index + 8*(i-1) + 0) = array(1,5);
        DataFrame(1,data_index + 8*(i-1) + 1) = array(1,6);
        DataFrame(1,data_index + 8*(i-1) + 2) = array(1,7);
        DataFrame(1,data_index + 8*(i-1) + 3) = array(1,8);
    case 'Float'
        array = typecast(single(Data(1,i)),'uint8');
        DataFrame(1,data_index + 4*(i-1) + 0) = array(1,1);
        DataFrame(1,data_index + 4*(i-1) + 1) = array(1,2);
        DataFrame(1,data_index + 4*(i-1) + 2) = array(1,3);
        DataFrame(1,data_index + 4*(i-1) + 3) = array(1,4);
   end
end 

%% Calculate checksum
checksum = rem(sum(uint32(DataFrame)),256);
DataFrame(1,length+2) = checksum;

%% Return HarpDataFrame
HarpDataFrame = DataFrame;

end

