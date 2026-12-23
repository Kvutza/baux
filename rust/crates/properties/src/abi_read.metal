kernel void abi_read(constant WaveShape& w [[buffer(0)]],
                     constant ShardStats& s [[buffer(1)]],
                     device uint* output [[buffer(2)]],
                     constant EncodeShape& e [[buffer(3)]]) {
    output[0]=w.blocks; output[1]=w.tokens; output[2]=w.proposal_start;
    output[3]=w.intra; output[4]=w.vocabulary; output[5]=w.shards;
    output[6]=as_type<uint>(w.temperature); output[7]=w.score;
    output[8]=as_type<uint>(s.maximum); output[9]=as_type<uint>(s.sum);
    output[10]=as_type<uint>(s.target); output[11]=as_type<uint>(s.best);
    output[12]=s.token; output[13]=s.reserved;
    output[14]=e.rows; output[15]=e.width; output[16]=e.vocabulary; output[17]=e.patch;
}
