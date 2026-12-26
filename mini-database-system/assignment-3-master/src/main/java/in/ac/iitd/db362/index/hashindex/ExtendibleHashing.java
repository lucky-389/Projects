package in.ac.iitd.db362.index.hashindex;

import java.time.LocalDate;
import java.time.format.DateTimeParseException;
import java.util.ArrayList;
import java.util.List;

import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.Logger;

import in.ac.iitd.db362.index.Index;
import in.ac.iitd.db362.parser.QueryNode;


/**
 * Starter code for Extendible Hashing
 * @param <T> The type of the key.
 */
public class ExtendibleHashing<T> implements Index<T> {

    protected static final Logger logger = LogManager.getLogger();
    private String attribute; // attribute that we are indexing

   // Note: Do not rename the variable! You can initialize it to a different value for testing your code.
    public static int INITIAL_GLOBAL_DEPTH = 10;


    // Note: Do not rename the variable! You can initialize it to a different value for testing your code.
    public static int BUCKET_SIZE = 4;

    private int globalDepth;

    // directory is the bucket address table backed by an array of bucket pointers
    // the array offset (can be computed using the provided hashing scheme) allows accessing the bucket
    private Bucket<T>[] directory;


    /** Constructor */
    @SuppressWarnings("unchecked")
    public ExtendibleHashing(String attribute) {
        this.globalDepth = INITIAL_GLOBAL_DEPTH;
        int directorySize = 1 << globalDepth;
        this.directory = new Bucket[directorySize];
        for (int i = 0; i < directorySize; i++) {
            directory[i] = new Bucket<>(globalDepth);
        }
        this.attribute = attribute;
    }


    @Override
    public List<Integer> evaluate(QueryNode node) {
        logger.info("Evaluating predicate using Hash index on attribute " + attribute + " for operator " + node.operator);
        // TODO: Implement me!
        ArrayList<Integer> result = new ArrayList<>();
        T key = convertToType(node.value);
        int idx = hashv(key, globalDepth);
        Bucket<T> curr = directory[idx];
        while (curr != null)
        {
            for (int i = 0 ; i<curr.size ; i++)
            {
                result.add(curr.values[i]);
            }
            curr = curr.next;
        }
        return result;
    }

    @Override
    public void insert(T key, int rowId)
    {
        // TODO: Implement insertion logic with bucket splitting and/or doubling the address table
        int idx = hashv(key, globalDepth);
        if (directory[idx].next == null)
        {
            if (directory[idx].size < BUCKET_SIZE)
            {
                directory[idx].keys[directory[idx].size] = key;
                directory[idx].values[directory[idx].size] = rowId;
                directory[idx].size++;
                return;
            }
            boolean allsame = true;
            for (int i = 1 ; i<directory[idx].size ; i++)
            {
                if (directory[idx].keys[i] != directory[idx].keys[i-1])
                {
                    allsame = false;
                    break;
                }
            }
            if (allsame)
            {
                if (directory[idx].keys[0] == key)
                {
                    Bucket<T> newbuck = new Bucket<>(directory[idx].localDepth);
                    newbuck.size = 1;
                    newbuck.keys[0] = key;
                    newbuck.values[0] = rowId;
                    newbuck.next = directory[idx];
                    directory[idx] = newbuck;
                    return;
                }
                if (directory[idx].localDepth == globalDepth)
                {
                    doubledirectory();
                }
                boolean off = true;
                boolean on = true;
                idx = hashv(key, globalDepth);
                for (int i = 0 ; i<directory[idx].size ; i++)
                {
                    if ((hashv(directory[idx].keys[i], directory[idx].localDepth + 1) & (1)) != 0)
                    {
                        off = false;
                    }
                    else
                    {
                        on = false;
                    }
                }
                if ((idx & 1) != 0)
                {
                    off = false;
                }
                else
                {
                    on = false;
                }
                if (!(on | off))
                {
                    addbucket(idx, key, rowId);
                }
                else
                {
                    directory[idx].localDepth++;
                    insert(key, rowId);
                }
                return;
            }
            if (directory[idx].localDepth == globalDepth)
            {
                doubledirectory();
            }
            addbucket(idx, key, rowId);
            return;
        }
        if (directory[idx].keys[0] == key)
        {
            if (directory[idx].size < BUCKET_SIZE)
            {
                directory[idx].keys[directory[idx].size] = key;
                directory[idx].values[directory[idx].size] = rowId;
                directory[idx].size++;
                return;
            }
            Bucket<T> newbuck = new Bucket<>(directory[idx].localDepth);
            newbuck.size = 1;
            newbuck.keys[0] = key;
            newbuck.values[0] = rowId;
            newbuck.next = directory[idx];
            directory[idx] = newbuck;
            return;
        }
        if (directory[idx].localDepth == globalDepth)
        {
            doubledirectory();
        }
        Bucket<T> newbuck = new Bucket<>(directory[idx].localDepth+1);
        directory[idx].localDepth++;
        Bucket<T> oldbuck = directory[idx];
        newbuck.size = 1;
        newbuck.keys[0] = key;
        newbuck.values[0] = rowId;
        int idx1 = hashv(key, directory[idx].localDepth);
        int idx2 = idx1 | 1;
        idx1 = idx2 ^ 1;
        int diff = globalDepth - directory[idx].localDepth;
        for (int i = 0 ; i<(1 << diff) ; i++)
        {
            int ind1 = (idx1 << diff) + i;
            int ind2 = (idx2 << diff) + i;
            directory[ind1] = oldbuck;
            directory[ind2] = newbuck;
        }
        return;
    }


    @Override
    public boolean delete(T key) {
        // TODO: (Bonus) Implement deletion logic with bucket merging and/or shrinking the address table
        return false;
    }


    @Override
    public List<Integer> search(T key) 
    {
        int idx = hashv(key, globalDepth);
        ArrayList<Integer> result = new ArrayList<>();
        // TODO
        return result;
    }

    /**
     * Note: Do not remove this function!
     * @return
     */
    public int getGlobalDepth() {
        return globalDepth;
    }

    /**
     * Note: Do not remove this function!
     * @param bucketId
     * @return
     */
    public int getLocalDepth(int bucketId) {
        return directory[bucketId].localDepth;
    }

    /**
     * Note: Do not remove this function!
     * @return
     */
    public int getBucketCount() {
        return directory.length;
    }


    public void printTable() {
        // TODO: You don't have to, but its good to print for small scale debugging
    }

    @Override
    public String prettyName() {
        return "Hash Index";
    }

    private void addbucket(int idx, T key, int rowId)
    {
        Bucket<T> newbuck = new Bucket<>(directory[idx].localDepth+1);
        ArrayList<T> keys = new ArrayList<>();
        ArrayList<Integer> values = new ArrayList<>();
        for (int i = 0 ; i<directory[idx].size ; i++)
        {
            keys.add(directory[idx].keys[i]);
            values.add(directory[idx].values[i]);
        }
        keys.add(key);
        values.add(rowId);
        directory[idx].size = 0;
        directory[idx].localDepth++;
        // directory[idx2] = newbuck;
        // directory[idx1].size = 0;
        // directory[idx1].localDepth++;
        for (int i = 0 ; i<keys.size() ; i++)
        {
            if (((hashv(keys.get(i), directory[idx].localDepth)) & 1) == 0)
            {
                directory[idx].keys[directory[idx].size] = keys.get(i);
                directory[idx].values[directory[idx].size] = values.get(i);
                directory[idx].size++;
            }
            else
            {
                newbuck.keys[newbuck.size] = keys.get(i);
                newbuck.values[newbuck.size] = values.get(i);
                newbuck.size++;
            }
        }
        int idx1 = hashv(key, directory[idx].localDepth);
        int idx2 = idx1 | 1;
        idx1 = idx2 ^ 1;
        int diff = globalDepth - directory[idx].localDepth;
        Bucket<T> oldbuck = directory[idx];
        for (int i = 0 ; i<(1 << diff) ; i++)
        {
            int ind1 = (idx1 << diff) + i;
            int ind2 = (idx2 << diff) + i;
            directory[ind1] = oldbuck;
            directory[ind2] = newbuck;
        }
    }

    private void doubledirectory()
    {
        int newSize = directory.length * 2;
        Bucket<T>[] newDirectory = new Bucket[newSize];
        for (int i = 0; i < directory.length; i++)
        {
            newDirectory[2*i] = directory[i];
            newDirectory[2*i+1] = directory[i];
        }
        directory = newDirectory;
        globalDepth++;
    }

    private int hashv(T key, int depth)
    {
        int idx = 0;
        if (key instanceof Integer)
        {
            idx = HashingScheme.getDirectoryIndex((Integer) key, depth);
        }
        else if (key instanceof Double)
        {
            idx = HashingScheme.getDirectoryIndex((Double) key, depth);
        }
        else if (key instanceof String)
        {
            idx = HashingScheme.getDirectoryIndex((String) key, depth);
        }
        else if (key instanceof LocalDate)
        {
            idx = HashingScheme.getDirectoryIndex((LocalDate) key, depth);
        }
        else
        {
            throw new IllegalArgumentException("Unsupported key type");
        }
        return idx;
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

}