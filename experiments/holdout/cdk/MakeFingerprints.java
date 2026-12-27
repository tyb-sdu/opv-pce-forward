import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.BitSet;

import org.openscience.cdk.fingerprint.Fingerprinter;
import org.openscience.cdk.fingerprint.CircularFingerprinter;
import org.openscience.cdk.interfaces.IAtomContainer;
import org.openscience.cdk.silent.SilentChemObjectBuilder;
import org.openscience.cdk.smiles.SmilesParser;

public final class MakeFingerprints {
    private static final int SIZE = 1024;

    private static String binaryString(BitSet bits) {
        char[] value = new char[SIZE];
        for (int i = 0; i < SIZE; i++) {
            value[i] = bits.get(i) ? '1' : '0';
        }
        return new String(value);
    }

    public static void main(String[] args) throws Exception {
        SmilesParser parser = new SmilesParser(SilentChemObjectBuilder.getInstance());
        Fingerprinter path7 = new Fingerprinter(SIZE, 7);
        Fingerprinter path8 = new Fingerprinter(SIZE, 8);
        // Raise the enumeration limit for large conjugated molecules without altering the path depths.
        path7.setPathLimit(1000000);
        path8.setPathLimit(1000000);
        CircularFingerprinter circular = new CircularFingerprinter(CircularFingerprinter.CLASS_ECFP4, SIZE);
        circular.setPerceiveStereo(false);

        int failed = 0;
        try (BufferedReader input = Files.newBufferedReader(Path.of(args[0]));
             BufferedWriter output = Files.newBufferedWriter(Path.of(args[1]))) {
            for (String line; (line = input.readLine()) != null;) {
                int tab = line.indexOf('\t');
                String id = line.substring(0, tab);
                String smiles = line.substring(tab + 1);
                try {
                    IAtomContainer molecule = parser.parseSmiles(smiles);
                    String fp7 = binaryString(path7.getBitFingerprint(molecule.clone()).asBitSet());
                    String fp8 = binaryString(path8.getBitFingerprint(molecule.clone()).asBitSet());
                    String ecfp4 = binaryString(circular.getBitFingerprint(molecule).asBitSet());
                    output.write(id + "\t" + fp7 + "\t" + fp8 + "\t" + ecfp4 + "\n");
                } catch (Exception error) {
                    failed++;
                    System.err.println("SMILES index " + id + ": " + error.getClass().getSimpleName() + " - " + error.getMessage());
                }
            }
        }
        if (failed > 0) {
            throw new IllegalStateException("Failed fingerprint calculations: " + failed);
        }
    }
}
