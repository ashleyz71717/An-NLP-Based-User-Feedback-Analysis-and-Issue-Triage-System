import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

public class ReviewExportCheck {
    record IssueKey(String issueId, String decision) {}

    public static void main(String[] args) throws IOException {
        if (args.length != 2) {
            System.err.println("请依次提供反馈明细和问题汇总的 CSV 路径。");
            System.exit(1);
        }

        List<List<String>> details = readCsv(Path.of(args[0]));
        List<List<String>> summary = readCsv(Path.of(args[1]));
        List<String> errors = new ArrayList<>();

        List<String> detailHeader = details.get(0);
        int incomingId = column(detailHeader, "incoming_id");
        int detailIssue = column(detailHeader, "issue_id");
        int detailDecision = column(detailHeader, "decision");

        Set<String> seenIds = new HashSet<>();
        Map<IssueKey, Integer> detailCounts = new LinkedHashMap<>();

        for (List<String> row : details.subList(1, details.size())) {
            String id = row.get(incomingId);
            if (!seenIds.add(id)) {
                errors.add("明细反馈编号重复：" + id);
            }

            IssueKey key = new IssueKey(row.get(detailIssue), row.get(detailDecision));
            detailCounts.merge(key, 1, Integer::sum);
        }

        List<String> summaryHeader = summary.get(0);
        int summaryIssue = column(summaryHeader, "issue_id");
        int summaryDecision = column(summaryHeader, "decision");
        int feedbackCount = column(summaryHeader, "feedback_count");

        Map<IssueKey, Integer> summaryCounts = new LinkedHashMap<>();
        for (List<String> row : summary.subList(1, summary.size())) {
            IssueKey key = new IssueKey(row.get(summaryIssue), row.get(summaryDecision));
            int count = Integer.parseInt(row.get(feedbackCount));
            if (summaryCounts.putIfAbsent(key, count) != null) {
                errors.add("汇总分组重复：" + key);
            }
        }

        Set<IssueKey> allKeys = new LinkedHashSet<>(detailCounts.keySet());
        allKeys.addAll(summaryCounts.keySet());

        for (IssueKey key : allKeys) {
            int actual = detailCounts.getOrDefault(key, 0);
            Integer expected = summaryCounts.get(key);

            if (expected == null || actual != expected) {
                errors.add("%s：汇总 = %s，明细 = %d".formatted(
                        key, expected == null ? "缺少该分组" : expected, actual));
            }
        }

        if (!errors.isEmpty()) {
            errors.forEach(System.err::println);
            System.exit(1);
        }

        System.out.printf("校验通过：%d 条明细，%d 个汇总分组。%n",
                details.size() - 1, summaryCounts.size());
    }

    private static int column(List<String> header, String name) {
        int index = header.indexOf(name);
        if (index < 0) {
            throw new IllegalArgumentException("CSV 缺少列：" + name);
        }
        return index;
    }

    // 读取页面导出的 CSV，保留引号字段中的逗号和换行。
    private static List<List<String>> readCsv(Path path) throws IOException {
        String content = Files.readString(path);
        if (content.startsWith("\uFEFF")) {
            content = content.substring(1);
        }

        List<List<String>> rows = new ArrayList<>();
        List<String> row = new ArrayList<>();
        StringBuilder field = new StringBuilder();
        boolean quoted = false;

        for (int index = 0; index < content.length(); index++) {
            char character = content.charAt(index);

            if (character == '"') {
                if (quoted && index + 1 < content.length()
                        && content.charAt(index + 1) == '"') {
                    field.append('"');
                    index++;
                } else {
                    quoted = !quoted;
                }
            } else if (!quoted && character == ',') {
                row.add(field.toString());
                field.setLength(0);
            } else if (!quoted && (character == '\n' || character == '\r')) {
                row.add(field.toString());
                rows.add(row);
                row = new ArrayList<>();
                field.setLength(0);

                if (character == '\r' && index + 1 < content.length()
                        && content.charAt(index + 1) == '\n') {
                    index++;
                }
            } else {
                field.append(character);
            }
        }

        if (quoted) {
            throw new IOException("CSV 中有未闭合的引号：" + path);
        }
        if (!row.isEmpty() || field.length() > 0) {
            row.add(field.toString());
            rows.add(row);
        }
        if (rows.isEmpty()) {
            throw new IOException("CSV 文件为空：" + path);
        }

        int columnCount = rows.get(0).size();
        for (int index = 1; index < rows.size(); index++) {
            if (rows.get(index).size() != columnCount) {
                throw new IOException("CSV 第 " + (index + 1) + " 条记录的列数与表头不同：" + path);
            }
        }
        return rows;
    }
}