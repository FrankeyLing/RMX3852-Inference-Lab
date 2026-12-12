package cn.local.codebook;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.util.Arrays;

public final class DebugAccessTest {
    public static void main(String[] args) throws Exception {
        byte[] record=new byte[48];
        for(int i=0;i<16;i++)record[i]=(byte)i;
        String digest="f3c993c5ee36fc097fc0105aab4b78e8edae6f1b7874b746c72851de53d683f2";
        for(int i=0;i<32;i++)record[16+i]=(byte)Integer.parseInt(digest.substring(i*2,i*2+2),16);
        DebugAccess access=DebugAccess.read(new ByteArrayInputStream(record));
        char[] correct="local-only-example".toCharArray();
        if(!access.accepts(correct)||!Arrays.equals(correct,new char[correct.length])||
            access.accepts("local-only-Example".toCharArray())||access.accepts(new char[0])||
            access.accepts(new char[257]))throw new AssertionError("Password or wipe failed");
        for(int len:new int[]{0,16,47,49}){
            try{
                DebugAccess.read(new ByteArrayInputStream(Arrays.copyOf(record,len)));
                throw new AssertionError("Unexpected record length");
            }catch(IOException expected){}
        }
        System.out.println("Local verifier, exact matching and malformed input checks passed.");
    }
}
