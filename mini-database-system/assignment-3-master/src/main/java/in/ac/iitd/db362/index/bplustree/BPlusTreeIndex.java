package in.ac.iitd.db362.index.bplustree;

import java.time.LocalDate;
import java.time.format.DateTimeParseException;
import java.util.ArrayList;
 import java.util.LinkedList;
import java.util.List;
 import java.util.Queue;

import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.Logger;

import in.ac.iitd.db362.index.Index;
import in.ac.iitd.db362.parser.Operator;
import in.ac.iitd.db362.parser.QueryNode;
/**
 * Starter code for BPlusTree Implementation
 * @param <T> The type of the key.
 */
public class BPlusTreeIndex<T extends Comparable<? super T>> implements Index<T> {

    protected static final Logger logger = LogManager.getLogger();

    public static int ORDER = 10;
    private String attribute;
    private Node<T, Integer> root;
    private final int order;

    public BPlusTreeIndex(String attribute) {
        System.out.println("Creating B+ Tree Index on attribute " + attribute);
        this.attribute = attribute;
        this.order = ORDER;
        this.root = new Node<>();
        this.root.isLeaf = true;
    }

    @Override
    public List<Integer> evaluate(QueryNode node)
    {
        logger.info("Evaluating predicate using B+ Tree index on attribute " + attribute + " for operator " + node.operator);
        if (root == null)
        {
            return List.of();
        }
        if (root.keys.isEmpty())
        {
            return List.of();
        }
        T key = convertToType(node.value);
        if (node.operator == Operator.EQUALS)
        {
            return search(key);
        }
        else if (node.operator == Operator.LT)
        {
            T k = smallestkey(root);
            if (key instanceof Double && k instanceof Integer)
            {
                if (Math.ceil((Double) key) == Math.floor((Double) key))
                {
                    key = (T) Integer.valueOf((int) Math.floor((Double) key));
                }
                else
                {
                    key = (T) Integer.valueOf((int) Math.ceil((Double) key));
                }
            }
            return rangeQuery(k, true, key, false);
        }
        else if (node.operator == Operator.GT)
        {
            T k = largestkey(root);
            if (key instanceof Double && k instanceof Integer)
            {
                if (Math.ceil((Double) key) == Math.floor((Double) key))
                {
                    key = (T) Integer.valueOf((int) Math.floor((Double) key));
                }
                else
                {
                    key = (T) Integer.valueOf((int) Math.floor((Double) key));
                }
            }
            return rangeQuery(key, false, k, true);
        }
        else if (node.operator == Operator.RANGE)
        {
            T k = smallestkey(root);
            T key2 = convertToType(node.secondValue);
            if (key instanceof Double && k instanceof Integer)
            {
                if (Math.ceil((Double) key) == Math.floor((Double) key))
                {
                    key = (T) Integer.valueOf((int) Math.floor((Double) key));
                }
                else
                {
                    key = (T) Integer.valueOf((int) Math.floor((Double) key));
                }
            }
            if (key2 instanceof Double && k instanceof Integer)
            {
                if (Math.ceil((Double) key2) == Math.floor((Double) key2))
                {
                    key2 = (T) Integer.valueOf((int) Math.floor((Double) key2));
                }
                else
                {
                    key2 = (T) Integer.valueOf((int) Math.floor((Double) key2));
                }
            }
            return rangeQuery(key, false, key2, false);
        }
        return null;
    }

    @Override
    public void insert(T key, int rowId)
    {
        // System.out.println("inserting");
        if (root.keys == null)
        {
            root.keys = new ArrayList<>();
            root.values = new ArrayList<>();
            root.children = new ArrayList<>();
        }
        List<Node<T, Integer>> nodes = splitntravel(root, key, rowId);
        if (nodes != null)
        {
            System.out.println("splitting root");
            Node<T, Integer> node1 = nodes.get(0);
            Node<T, Integer> node2 = nodes.get(1);
            Node<T, Integer> newRoot = new Node<>();
            newRoot.keys = new ArrayList<>();
            newRoot.values = new ArrayList<>();
            newRoot.children = new ArrayList<>();
            newRoot.keys.add(smallestkey(node2));
            newRoot.children.add(node1);
            newRoot.children.add(node2);
            newRoot.isLeaf = false;
            root = newRoot;
        }
    }

    @Override
    public boolean delete(T key)
    {
        if (root == null)
        {
            return false;
        }
        return false;
    }

    @Override
    public List<Integer> search(T key) {
        Node<T, Integer> leaf = findLeafNode(key);
        if (leaf.keys == null)
        {
            return List.of();
        }
        for (int i = 0 ; i<leaf.keys.size() ; i++)
        {
            if (comp(key, leaf.keys.get(i)) == 0)
            {
                // List<Integer> result = new ArrayList<>();
                // result.addAll(leaf.children.get(i).values);
                return new ArrayList(leaf.children.get(i).values);
            }
        }
        return List.of();
    }

    public List<Integer> rangeQuery(T startKey, boolean startInclusive, T endKey, boolean endInclusive)
    {
        List<Integer> result = new ArrayList<>();
        Node<T, Integer> curr = findLeafNode(startKey);
        if (curr.keys == null)
        {
            return List.of();
        }
        // System.out.println("curr: " + curr.keys);
        while (curr != null)
        {
            for (int i = 0; i < curr.keys.size(); i++)
            {
                T key = curr.keys.get(i);
                if ((startInclusive ? comp(key, startKey) >= 0 : comp(key, startKey) > 0) && (endInclusive ? comp(key, endKey) <= 0 : comp(key, endKey) < 0))
                {
                    result.addAll(curr.children.get(i).values);
                }
            }
            // curr = curr.getNext();
            curr = curr.next;
        }
        return result;
    }

    public List<T> getAllKeys()
    {
        List<T> keys = new ArrayList<>();
        Node<T, Integer> curr = findLeftmostLeaf();
        while (curr != null)
        {
            keys.addAll(curr.keys);
            // curr = curr.getNext();
            curr = curr.next;
        }
        return keys;
    }

    public int getHeight()
    {
        int h = 0;
        Node<T, Integer> curr = root;
        while (!curr.isLeaf)
        {
            curr = curr.getChild(0);
            h++;
        }
        return h;
    }

    public int getOrder() {
        return order;
    }

    @Override
    public String prettyName() {
        return "B+Tree Index";
    }

    private List<Node<T, Integer>> splitntravel(Node<T, Integer> node, T key, int value)
    {
        if (node.isLeaf)
        {
            System.out.println("inserting in leaf");
            int i = 0;
            for (T k : node.keys)
            {
                if (comp(key, k) <= 0)
                {
                    break;
                }
                else
                {
                    i++;
                }
            }
            if (i < node.keys.size())
            {
                if (comp(key, node.keys.get(i)) == 0)
                {
                    addvalue(node.children.get(i), value);
                }
                else
                {
                    node.keys.add(i, key);
                    node.children.add(i, new Node<>());
                    node.children.get(i).values = new ArrayList<>();
                    node.children.get(i).values.add(value);
                }
            }
            else
            {
                node.keys.add(i, key);
                node.children.add(i, new Node<>());
                node.children.get(i).values = new ArrayList<>();
                node.children.get(i).values.add(value);
            }
            if (node.keys.size() <= order)
            {
                return null;
            }
            int mid = node.keys.size() / 2;
            Node<T, Integer> node2 = new Node<>();
            node2.isLeaf = true;
            node2.keys = new ArrayList<>(node.keys.subList(mid, node.keys.size()));
            node2.values = new ArrayList<>();
            // node2.values = node.values.subList(mid, node.values.size());
            node2.children = new ArrayList<>(node.children.subList(mid, node.children.size()));
            node.keys = new ArrayList<>(node.keys.subList(0, mid));
            // node.values = node.values.subList(0, mid);
            node.children = new ArrayList<>(node.children.subList(0, mid));
            node2.next = node.next;
            node.next = node2;
            return List.of(node, node2);
        }
        int i = 0;
        for (T k : node.keys)
        {
            if (comp(key, k) < 0)
            {
                break;
            }
            else
            {
                i++;
            }
        }
        List<Node<T, Integer>> nodes = splitntravel(node.getChild(i), key, value);
        if (nodes == null)
        {
            if (i != 0)
            {
                node.keys.set(i - 1, smallestkey(node.getChild(i)));
            }
            return null;
        }
        Node<T, Integer> node1 = nodes.get(0);
        Node<T, Integer> node2 = nodes.get(1);
        if (i != 0)
        {
            node.getChild(i - 1).next = node1;
        }
        node1.next = node2;
        if (i != node.keys.size())
        {
            node2.next = node.getChild(i + 1);
        }
        if (i != 0)
        {
            node.keys.set(i - 1, smallestkey(node1));
        }
        node.keys.add(i, smallestkey(node2));
        node.children.set(i, node1);
        node.children.add(i + 1, node2);

        if (node.keys.size() <= order)
        {
            return null;
        }
        int mid = node.keys.size() / 2;
        Node<T, Integer> node3 = new Node<>();
        node3.isLeaf = false;
        node3.keys = new ArrayList<>(node.keys.subList(mid+1, node.keys.size()));
        node3.values = new ArrayList<>();
        node3.children = new ArrayList<>(node.children.subList(mid+1, node.children.size()));
        node.keys = new ArrayList<>(node.keys.subList(0, mid));
        node.children = new ArrayList<>(node.children.subList(0, mid+1));

        return List.of(node, node3);
    }

    // remaining
    private boolean mergentravel(Node<T, Integer> node, T key)
    {
        if (node.isLeaf)
        {
            int i = node.keys.indexOf(key);
            if (i == -1)
            {
                return false;
            }
            node.keys.remove(i);
            node.children.remove(i);
            return true;
        }
        int i = 0;
        for (T k : node.keys)
        {
            if (comp(key, k) < 0)
            {
                break;
            }
            else
            {
                i++;
            }
        }
        if (mergentravel(node.children.get(i), key))
        {
            if (node.children.get(i).keys.size() >= (order + 1) / 2)
            {
                return false;
            }
            if (i != node.children.size() - 1 && node.children.get(i + 1).keys.size() > (order + 1) / 2)
            {
                Node<T, Integer> node1 = node.children.get(i);
                Node<T, Integer> node2 = node.children.get(i + 1);
                node1.keys.add(node2.keys.get(0));
                node1.children.add(node2.children.get(0));
                node2.keys.remove(0);
                node2.children.remove(0);
                node.keys.set(i, smallestkey(node2));
                return false;
            }
            else if (i != 0 && node.children.get(i - 1).keys.size() > (order + 1) / 2)
            {
                Node<T, Integer> node1 = node.children.get(i);
                Node<T, Integer> node2 = node.children.get(i - 1);
                node1.keys.add(0, node2.keys.get(node2.keys.size() - 1));
                node1.children.add(0, node2.children.get(node2.children.size() - 1));
                node2.keys.remove(node2.keys.size() - 1);
                node2.children.remove(node2.children.size() - 1);
                node.keys.set(i, smallestkey(node1));
                return false;
            }
            else if (i != node.children.size() - 1)
            {
                Node<T, Integer> node1 = node.children.get(i);
                Node<T, Integer> node2 = node.children.get(i + 1);
                // node1.keys.add()
                node1.keys.addAll(node2.keys);
                node1.children.addAll(node2.children);
                node1.next = node2.next;
                node.keys.remove(i);
                node.children.remove(i + 1);
                return node.keys.size() < (order + 1) / 2;
            }
            else
            {
                Node<T, Integer> node1 = node.children.get(i);
                Node<T, Integer> node2 = node.children.get(i - 1);
                node2.keys.addAll(node1.keys);
                node2.children.addAll(node1.children);
                node2.next = node1.next;
                node.keys.remove(i - 1);
                node.children.remove(i);
                return node.keys.size() < (order + 1) / 2;
            }
        }
        return false;
    }

    private Node<T, Integer> findLeafNode(T key) {
        Node<T, Integer> curr = root;
        while (!curr.isLeaf) {
            int i = 0;
            for (T k : curr.keys)
            {
                if (comp(key, k) < 0)
                {
                    break;
                }
                else
                {
                    i++;
                }
            }
            curr = curr.getChild(i);
        }
        return curr;
    }

    private T smallestkey(Node<T, Integer> node)
    {
        Node<T, Integer> curr = node;
        while (!curr.isLeaf)
        {
            curr = curr.getChild(0);
        }
        return curr.keys.get(0);
    }
    private T largestkey(Node<T, Integer> node)
    {
        Node<T, Integer> curr = node;
        while (!curr.isLeaf)
        {
            curr = curr.getChild(curr.keys.size());
        }
        return curr.keys.get(curr.keys.size() - 1);
    }

    private Node<T, Integer> findLeftmostLeaf() {
        Node<T, Integer> curr = root;
        while (!curr.isLeaf)
        {
            curr = curr.getChild(0);
        }
        return curr;
    }

    private void addvalue(Node<T, Integer> node, int value)
    {
        int i = 0;
        for (int v : node.values)
        {
            if (v >= value)
            {
                break;
            }
            else
            {
                i++;
            }
        }
        node.values.add(i, value);
    }
    
    private int comp(T k1, T k2)
    {
        if (k1 instanceof Integer && k2 instanceof Integer)
        {
            return ((Integer) k1).compareTo((Integer) k2);
        } 
        if (k1 instanceof String && k2 instanceof String)
        {
            return ((String) k1).compareTo((String) k2);
        }
        if (k1 instanceof Double && k2 instanceof Double)
        {
            return ((Double) k1).compareTo((Double) k2);
        }
        if (k1 instanceof LocalDate && k2 instanceof LocalDate)
        {
            return ((LocalDate) k1).compareTo((LocalDate) k2);
        }
        return 0;
    }

    private T convertToType(String value)
    {
        try
        {
            return (T) Integer.valueOf(value);
        }
        catch (NumberFormatException e1)
        {
            try
            {
                return (T) Double.valueOf(value);
            }
            catch (NumberFormatException e2) {
                try
                {
                    return (T) LocalDate.parse(value);
                }
                catch (DateTimeParseException e3) {
                    return (T) value;  // Default to String
                }
            }
        }
    }

    public void printTree() {
        if (root == null) {
            System.out.println("Tree is empty.");
            return;
        }

        Queue<Node<T, Integer>> queue = new LinkedList<>();
        queue.add(root);

        while (!queue.isEmpty()) {
            int levelSize = queue.size();

            // Print all nodes at the current level
            for (int i = 0; i < levelSize; i++) {
                Node<T, Integer> node = queue.poll();

                // Print internal nodes
                if (!node.isLeaf) {
                    System.out.print("[");
                    for (T key : node.keys) {
                        System.out.print(key + " ");
                    }
                    System.out.print("] ");

                    // Add children to queue for the next level
                    queue.addAll(node.children);
                }
                // Print leaf nodes with values
                else {
                    System.out.print("(");
                    for (int j = 0; j < node.keys.size(); j++) {
                        System.out.print(node.keys.get(j) + " -> " + node.children.get(j).values + "  ");
                    }
                    System.out.print(") ");
                }
            }
            System.out.println(); // Move to the next level
        }
    }

    public static void main(String[] args) {
        BPlusTreeIndex<Integer> tree = new BPlusTreeIndex<>("testAttr");
        System.out.println("Inserting keys...");
        int[] keysToInsert = {
            50, 20, 10, 20, 30, 40, 10, 60, 70, 80, 90, 100,
            10, 40, 40, 95, 1, 5
        };

        for (int i = 0; i < keysToInsert.length; i++) {
            tree.insert(keysToInsert[i], i); // rowId = i
        }

        // ✅ Test 1: Keys are sorted
        List<Integer> allKeys = tree.getAllKeys();
        System.out.println("All keys: " + allKeys);
        for (int i = 0; i < allKeys.size() - 1; i++) {
            if (allKeys.get(i) > allKeys.get(i + 1)) {
                throw new RuntimeException("❌ Keys not sorted! Error at index " + i);
            }
        }
        System.out.println("✅ All keys are in sorted order.");

        // ✅ Test 2: Height Check
        int height = tree.getHeight()+1;
        System.out.println("Tree height: " + height);
        if (height < 2) throw new RuntimeException("❌ Height too small! Expected >= 2 for 18 inserts with ORDER=10");
        System.out.println("✅ Tree height is plausible.");

        // ✅ Test 3: Duplicates Handling — Check rowIds
        List<Integer> r10 = tree.search(10);
        List<Integer> r20 = tree.search(20);
        List<Integer> r40 = tree.search(40);
        System.out.println("Search(10): " + r10);
        System.out.println("Search(20): " + r20);
        System.out.println("Search(40): " + r40);

        if (r10.size() != 3 || r20.size() != 2 || r40.size() != 3)
            throw new RuntimeException("❌ Duplicate keys missing rowIds (Expected 10→3, 20→2, 40→3)");

        System.out.println("✅ Duplicate keys stored correctly with all rowIds.");

        // ✅ Test 4: Search Non-existing
        List<Integer> notFound = tree.search(999);
        if (!notFound.isEmpty())
            throw new RuntimeException("❌ Search(999) should return empty but got: " + notFound);
        System.out.println("✅ Search(999) returned empty as expected.");

        // ✅ Test 5: Range Query Check
        List<Integer> range = tree.rangeQuery(10, true, 40, true);
        System.out.println("RangeQuery(10 to 40): " + range);
        if (range.size() < 8)  // rough sanity: 10 (3), 20 (2), 30 (1), 40 (3) → total ≥ 9
            throw new RuntimeException("❌ Range query returned fewer results than expected.");
        System.out.println("✅ Range query looks good.");

        System.out.println("🎉 ALL TESTS PASSED 🎉");
    }
}


/*
 * bug positions:-
 * 1. In evaluate, while calling search function
 * 2. value in evaluate is string data type
 * 3. I had added ? super in bplustree definition
 */