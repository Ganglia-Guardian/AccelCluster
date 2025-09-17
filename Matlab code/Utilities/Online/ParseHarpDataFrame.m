function [Data, Timestamp] = ParseHarpDataFrame(HarpDataFrame)
% PARSEHARPDATAFRAME Parses a Data Frame according to Harp prototol.
%
%   ParseHarpDataFrame(HarpDataFrame)

%% Calculate Data array length
[dummy, frame_length] = size(HarpDataFrame);
size_of_type = bitand(HarpDataFrame(1,5), 15);
size_of_array = (frame_length - 12) / size_of_type;

Timestamp = NaN;

%% Return if no payload
if bitand(HarpDataFrame(1,5), 16) ~= 16
    Data = NaN(1);
    return
end    
    
%% Create Data array
switch HarpDataFrame(1,5)
    case 1 + 16 % U8
        Data = zeros(1, size_of_array, 'uint8');
    case 129 + 16 % S8
        Data = zeros(1, size_of_array, 'int8');
    
    case 2 + 16 % U16
        Data = zeros(1, size_of_array, 'uint16');
    case 130 + 16 % S16
        Data = zeros(1, size_of_array, 'int16');        
    
    case 4 + 16 % U32
        Data = zeros(1, size_of_array, 'uint32');
    case 132 + 16 % S32
        Data = zeros(1, size_of_array, 'int32');        
    
    case 8 + 16 % U64
        Data = zeros(1, size_of_array, 'uint64');
    case 136 + 16 % S64
        Data = zeros(1, size_of_array, 'int64');
        
    case 68 + 16 % Float
        Data = zeros(1, size_of_array, 'single');
end

%% Fill Data array
data_index = 12;
for i = 1:size_of_array
    switch HarpDataFrame(1,5)
        case 1 + 16 % U8
            Data(1,1*i) = HarpDataFrame(1,data_index+(i-1)*1);
        case 129 + 16 % S8
            if HarpDataFrame(1,data_index+(i-1)*1) > 127
                Data(1,1*i) = int16(HarpDataFrame(1,data_index+(i-1)*1)) - 256
            else
                Data(1,1*i) = HarpDataFrame(1,data_index+(i-1)*1);
            end

        case 2 + 16 % U16
            byte1 = HarpDataFrame(1,data_index+(i-1)*2 + 0);
            byte2 = HarpDataFrame(1,data_index+(i-1)*2 + 1);
            Data(1,1*i) = typecast([byte1, byte2], 'uint16');
        case 130 + 16 % S16
            byte1 = HarpDataFrame(1,data_index+(i-1)*2 + 0);
            byte2 = HarpDataFrame(1,data_index+(i-1)*2 + 1);
            if typecast([byte1, byte2], 'uint16') > 32767
                Data(1,1*i) = int32(typecast([byte1, byte2], 'uint16')) - 65536;
            else
                Data(1,1*i) = typecast([byte1, byte2], 'uint16');
            end

        case 4 + 16 % U32
            byte1 = HarpDataFrame(1,data_index+(i-1)*4 + 0);
            byte2 = HarpDataFrame(1,data_index+(i-1)*4 + 1);
            byte3 = HarpDataFrame(1,data_index+(i-1)*4 + 2);
            byte4 = HarpDataFrame(1,data_index+(i-1)*4 + 3);
            Data(1,1*i) = typecast([byte1, byte2, byte3, byte4], 'uint32');
        case 132 + 16 % S32
            byte1 = HarpDataFrame(1,data_index+(i-1)*4 + 0);
            byte2 = HarpDataFrame(1,data_index+(i-1)*4 + 1);
            byte3 = HarpDataFrame(1,data_index+(i-1)*4 + 2);
            byte4 = HarpDataFrame(1,data_index+(i-1)*4 + 3);
            if typecast([byte1, byte2, byte3, byte4], 'uint32') > 2147483647
                Data(1,1*i) = int64(typecast([byte1, byte2, byte3, byte4], 'uint32')) - 4294967296;
            else
                Data(1,1*i) = typecast([byte1, byte2, byte3, byte4], 'uint32');
            end

        case 8 + 16 % U64
            % Not implemented yet
        case 136 + 16 % S64
            % Not implemented yet

        case 68 + 16 % Float
            byte1 = HarpDataFrame(1,data_index+(i-1)*4 + 0);
            byte2 = HarpDataFrame(1,data_index+(i-1)*4 + 1);
            byte3 = HarpDataFrame(1,data_index+(i-1)*4 + 2);
            byte4 = HarpDataFrame(1,data_index+(i-1)*4 + 3);
            Data(1,1*i) = typecast([byte1, byte2, byte3, byte4], 'single');
    end

end

