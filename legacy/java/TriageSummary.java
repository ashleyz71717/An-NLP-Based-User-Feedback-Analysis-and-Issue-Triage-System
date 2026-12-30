import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

public class TriageSummary {
    public static void main(String[] args) throws IOException {
        if (args.length > 1) {
            System.err.println("用法: java java/TriageSummary.java [分诊摘要文件]");
            System.exit(1);
        }
        Path inputPath = Path.of(args.length == 1 ? args[0] : "triage_eval.tsv");
        for (String line : Files.readAllLines(inputPath, StandardCharsets.UTF_8)) {
            String[] fields = line.split("\\t", 3);
            if (fields.length != 3) {
                throw new IllegalArgumentException("Expected three TSV fields: " + line);
            }
            System.out.printf("[%s] %s - %s%n", fields[0], fields[1], fields[2]);
        }
    }
}
