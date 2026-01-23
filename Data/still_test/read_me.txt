Command: 1: Read, 2: Write, 3: Event
RegisterAddress: The address of the register.
Port: The port of the Harp Data Frame (255 means the main device).
Reserved: Reserved for future use.
Timestamp: Harp timestamps (probably Unix UTC time) when the command was executed (in seconds).
Error: 0: No error, 1: Device reported an error
Type: Type of the Data. 1: U8, 2: U16, 4: U32, 8: U64, 129: I8, 130: I16, 132: I32, 136: I64, 68: Float
NumberOfElements: Number of data elements on the command. Equal to 1 if a single element or above 1 if an array of elements.
BitDemuxAtTheEnd: 0: No bit elements demultiplexer on the end of the command line, 1: Bit elements and the end (always 1 when it's a single element)
DataElement0: First data element of the command (unique if the command has only a single element).