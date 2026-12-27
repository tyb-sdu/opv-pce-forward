import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.BitSet;

import org.openscience.cdk.fingerprint.Fingerprinter;
import org.openscience.cdk.interfaces.IAtomContainer;
import org.openscience.cdk.silent.SilentChemObjectBuilder;
import org.openscience.cdk.smiles.SmilesParser;

public final class WiderFingerprints {
    public static void main(String[] args) throws Exception {
        SmilesParser parser = new SmilesParser(SilentChemObjectBuilder.getInstance());
        Fingerprinter fingerprint = new Fingerprinter(4096, 8);
        fingerprint.setPathLimit(1000000);
        try (BufferedReader in = Files.newBufferedReader(Path.of(args[0]));
             BufferedWriter out = Files.newBufferedWriter(Path.of(args[1]))) {
            for (String line; (line = in.readLine()) != null;) {
                int tab = line.indexOf('\t');
                IAtomContainer molecule = parser.parseSmiles(line.substring(tab + 1));
                BitSet bits = fingerprint.getBitFingerprint(molecule).asBitSet();
                char[] buffer = new char[4096];
                for (int i = 0; i < buffer.length; i++) {
                    buffer[i] = bits.get(i) ? '1' : '0';
                }
                out.write(line.substring(0, tab) + "\t" + new String(buffer) + "\n");
            }
        }
    }
}
