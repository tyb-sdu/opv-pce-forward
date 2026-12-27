import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.BitSet;

import org.openscience.cdk.fingerprint.Fingerprinter;
import org.openscience.cdk.silent.SilentChemObjectBuilder;
import org.openscience.cdk.smiles.SmilesParser;

public final class PathFingerprint {
    public static void main(String[] args) throws Exception {
        SmilesParser parser = new SmilesParser(SilentChemObjectBuilder.getInstance());
        Fingerprinter fp = new Fingerprinter(1024, 8);
        fp.setPathLimit(1_000_000);
        BufferedReader reader = new BufferedReader(
            new InputStreamReader(System.in, StandardCharsets.UTF_8));
        for (String smiles; (smiles = reader.readLine()) != null; ) {
            BitSet bits = fp.getBitFingerprint(parser.parseSmiles(smiles)).asBitSet();
            StringBuilder line = new StringBuilder(1024);
            for (int i = 0; i < 1024; i++) {
                line.append(bits.get(i) ? '1' : '0');
            }
            System.out.println(line);
        }
    }
}
