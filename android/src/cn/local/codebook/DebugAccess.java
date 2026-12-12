package cn.local.codebook;

import java.io.DataInputStream;
import java.io.InputStream;
import java.security.GeneralSecurityException;
import java.security.MessageDigest;
import java.util.Arrays;
import javax.crypto.SecretKeyFactory;
import javax.crypto.spec.PBEKeySpec;

/** This controls local settings only. No network or persisted unlocked state. */
final class DebugAccess {
    private final byte[] salt, expected;

    private DebugAccess(byte[] s, byte[] d) { salt=s;expected=d; }

    static DebugAccess read(InputStream source) throws java.io.IOException {
        try(DataInputStream in=new DataInputStream(source)) {
            byte[] s=new byte[16], d=new byte[32];
            in.readFully(s);
            in.readFully(d);
            if(in.read()!=-1)throw new java.io.IOException("Bad verifier size");
            return new DebugAccess(s,d);
        }
    }

    boolean accepts(char[] entered) throws GeneralSecurityException {
        PBEKeySpec spec=null;
        byte[] actual=null;
        try {
            if(entered.length==0||entered.length>256)return false;
            spec=new PBEKeySpec(entered,salt,120000,256);
            actual=SecretKeyFactory.getInstance("PBKDF2WithHmacSHA256").generateSecret(spec).getEncoded();
            return MessageDigest.isEqual(actual,expected);
        } finally {
            if(spec!=null)spec.clearPassword();
            if(actual!=null)Arrays.fill(actual,(byte)0);
            Arrays.fill(entered,'\0');
        }
    }
}
