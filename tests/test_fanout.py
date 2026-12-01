"""Test diskcache.fanout.FanoutCache."""

import collections as co
import hashlib
import io
import os
import os.path as op
import pathlib
import pickle
import shutil
import sqlite3
import subprocess as sp
import tempfile
import threading
import time
import warnings
from unittest import mock

import pytest

import diskcache as dc

warnings.simplefilter('error')
warnings.simplefilter('ignore', category=dc.EmptyDirWarning)


@pytest.fixture
def cache():
    with dc.FanoutCache() as cache:
        yield cache
    shutil.rmtree(cache.directory, ignore_errors=True)


def test_init(cache):
    default_settings = dc.DEFAULT_SETTINGS.copy()
    del default_settings['size_limit']
    for key, value in default_settings.items():
        assert getattr(cache, key) == value
    assert cache.size_limit == 2**27

    cache.check()

    for key, value in dc.DEFAULT_SETTINGS.items():
        setattr(cache, key, value)

    cache.check()


def test_init_path(cache):
    path = pathlib.Path(cache.directory)
    other = dc.FanoutCache(path)
    other.close()
    assert cache.directory == other.directory


def test_set_get_delete(cache):
    for value in range(100):
        cache.set(value, value)

    cache.check()

    for value in range(100):
        assert cache.get(value) == value

    cache.check()

    for value in range(100):
        assert value in cache

    cache.check()

    for value in range(100):
        assert cache.delete(value)
    assert cache.delete(100) is False

    cache.check()

    for value in range(100):
        cache[value] = value

    cache.check()

    for value in range(100):
        assert cache[value] == value

    cache.check()

    cache.clear()
    assert len(cache) == 0

    cache.check()


def test_set_timeout(cache):
    shards = mock.Mock()
    shard = mock.Mock()
    set_func = mock.Mock()

    shards.__getitem__ = mock.Mock(side_effect=lambda key: shard)
    shard.set = set_func
    set_func.side_effect = dc.Timeout

    with mock.patch.object(cache, '_shards', shards):
        assert not cache.set(0, 0)


def test_touch(cache):
    assert cache.set(0, None, expire=60)
    assert cache.touch(0, expire=None)
    assert cache.touch(0, expire=0)
    assert not cache.touch(0)


def test_touch_timeout(cache):
    shards = mock.Mock()
    shard = mock.Mock()
    touch_func = mock.Mock()

    shards.__getitem__ = mock.Mock(side_effect=lambda key: shard)
    shard.touch = touch_func
    touch_func.side_effect = dc.Timeout

    with mock.patch.object(cache, '_shards', shards):
        assert not cache.touch(0)


def test_add(cache):
    assert cache.add(0, 0)
    assert not cache.add(0, 1)
    assert cache.get(0) == 0


def test_add_timeout(cache):
    shards = mock.Mock()
    shard = mock.Mock()
    add_func = mock.Mock()

    shards.__getitem__ = mock.Mock(side_effect=lambda key: shard)
    shard.add = add_func
    add_func.side_effect = dc.Timeout

    with mock.patch.object(cache, '_shards', shards):
        assert not cache.add(0, 0)


def stress_add(cache, limit, results):
    total = 0
    for num in range(limit):
        if cache.add(num, num, retry=True):
            total += 1
            # Stop one thread from running ahead of others.
            time.sleep(0.001)
    results.append(total)


def test_add_concurrent():
    cache_directory = tempfile.mkdtemp(prefix='diskcache-add-concurrent-')
    try:
        limit = 1000

        # First generation: eight shard directories populated by concurrent
        # add operations. Each key is added exactly once across all threads.
        with dc.FanoutCache(cache_directory, shards=8) as cache:
            results = co.deque()

            threads = [
                threading.Thread(
                    target=stress_add, args=(cache, limit, results)
                )
                for _ in range(16)
            ]

            for thread in threads:
                thread.start()

            for thread in threads:
                thread.join()

            assert sum(results) == limit
            assert len(cache) == limit
            assert cache.check() == []

            digest = cache._hash
            rerouted = [
                num
                for num in range(limit)
                if digest(num) % 8 != digest(num) % 16
            ]
            assert rerouted  # The 8 -> 16 remap strands a share of keys.

        # Restart with sixteen shards. The changed shard count is treated
        # as a migration: old keys are found through the previous layout.
        with dc.FanoutCache(cache_directory, shards=16) as cache:
            assert cache._legacy_counts == (8,)
            digest = cache._hash

            def shard_rows(index):
                connection = sqlite3.connect(
                    op.join(cache_directory, '%03d' % index, 'cache.db')
                )
                try:
                    return dict(
                        connection.execute('SELECT key, value FROM Cache')
                    )
                finally:
                    connection.close()

            # The next write to a stranded key routes to the new shard and
            # the old-generation copy is removed after the new one commits.
            write_key = next(
                num
                for num in range(limit)
                if digest(num) % 8 != digest(num) % 16
            )
            old_index = digest(write_key) % 8
            new_index = digest(write_key) % 16
            assert old_index != new_index
            assert shard_rows(old_index).get(write_key) == write_key

            cache[write_key] = write_key + 10_000

            assert cache[write_key] == write_key + 10_000
            assert shard_rows(new_index).get(write_key) == write_key + 10_000
            assert write_key not in shard_rows(old_index)

            # Concurrent reads see both generations and incrementally move
            # every remaining old key into its new shard, one key at a time
            # (the keyspace is never scanned for migration).
            errors = []

            def read_slice(thread_id):
                try:
                    for num in range(thread_id, limit, 16):
                        expected = (
                            write_key + 10_000 if num == write_key else num
                        )
                        assert cache.get(num) == expected
                except BaseException as error:  # pragma: no cover - debug
                    errors.append(error)

            threads = [
                threading.Thread(target=read_slice, args=(thread_id,))
                for thread_id in range(16)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()

            assert errors == []
            assert len(cache) == limit
            assert cache.check() == []

            # Each key has exactly one copy across the two generations.
            locations = {}
            for index in range(16):
                for key in shard_rows(index):
                    assert key not in locations
                    locations[key] = index
            assert set(locations) == set(range(limit))
            assert locations[write_key] == new_index

            # A key relocated by a read now lives in its new shard only.
            read_key = next(
                num
                for num in range(limit)
                if num != write_key and digest(num) % 8 != digest(num) % 16
            )
            assert read_key in shard_rows(digest(read_key) % 16)
            assert read_key not in shard_rows(digest(read_key) % 8)

    finally:
        shutil.rmtree(cache_directory, ignore_errors=True)


def test_shard_count_migration_read_and_write():
    """8 -> 16 restart: old keys readable and relocated on access/write."""
    cache_directory = tempfile.mkdtemp(prefix='dc-migrate-basic-')
    try:
        big_value = b'file-value' * 20_000  # Larger than disk_min_file_size.

        with dc.FanoutCache(cache_directory, shards=8) as cache:
            cache.set(8, 80)  # Hash 8 routes old shard 0 -> new shard 8.
            cache.set(0, 0)  # Hash 0 stays in shard 0 under both counts.
            cache.set(9, 9)  # Old shard 1 -> new shard 9.
            cache.set('tagged', 'v', tag='red', expire=3600)
            cache.set(24, big_value)  # Rerouted file value: old 0 -> new 8.
            digest = cache._hash
            assert digest(8) % 8 == 0 and digest(8) % 16 == 8
            assert digest(24) % 8 == 0 and digest(24) % 16 == 8

        with dc.FanoutCache(cache_directory, shards=16) as cache:
            assert cache._generations == (8, 16)
            assert cache._legacy_counts == (8,)

            assert 8 in cache
            assert 24 in cache

            # Reads serve the old generation and lazily relocate the key.
            assert cache.get(8) == 80
            assert cache.get(0) == 0
            value, expire_time, tag = cache.get(
                'tagged', expire_time=True, tag=True
            )
            assert (value, tag) == ('v', 'red')
            assert expire_time is not None

            # A file handle can still read the value from the old directory.
            with cache.read(24) as reader:
                assert reader.read() == big_value

            # The next regular read moves the file value into the new shard
            # and removes the old row together with its value file.
            assert cache.get(24) == big_value
            assert cache.check() == []
            assert len(cache) == 5

            # A write to an unread stranded key commits to the new shard and
            # purges the old-generation copy.
            assert cache.set(9, 900) is True
            assert cache.get(9) == 900
            assert cache.check() == []

        # Reopening with the same shard count keeps the generation history.
        with dc.FanoutCache(cache_directory, shards=16) as cache:
            assert cache._legacy_counts == (8,)
            assert cache.get(8) == 80
            assert cache.get(9) == 900
            assert cache.check() == []
    finally:
        shutil.rmtree(cache_directory, ignore_errors=True)


def test_shard_count_migration_crud():
    """Add/pop/delete/delitem/incr/touch work across both generations."""
    cache_directory = tempfile.mkdtemp(prefix='dc-migrate-crud-')
    try:
        with dc.FanoutCache(cache_directory, shards=8) as cache:
            for key in range(64):
                cache.set(key, key)
            cache.set('touch-me', 'x', expire=3600)
            digest = cache._hash
            stranded = [
                key for key in range(64) if digest(key) % 8 != digest(key) % 16
            ]
            assert len(stranded) > 10
            pop_key = stranded[0]
            delete_key = stranded[1]
            del_key = stranded[2]
            add_key = stranded[3]
            incr_key = stranded[4]

        with dc.FanoutCache(cache_directory, shards=16) as cache:
            # add respects the legacy copy and relocates the original value.
            assert cache.add(add_key, 999) is False
            assert cache.get(add_key) == add_key
            assert cache.add(999, 1) is True
            assert cache.get(999) == 1

            # incr continues from the value stored in the old generation.
            assert cache.incr(incr_key, 5, retry=True) == incr_key + 5
            assert cache.get(incr_key) == incr_key + 5

            # touch relocates the key and updates its expiry.
            assert cache.touch('touch-me', expire=100, retry=True) is True
            value, expire_time = cache.get('touch-me', expire_time=True)
            assert value == 'x' and expire_time is not None

            # pop removes a still-legacy key directly from its old shard.
            assert cache.pop(pop_key) == pop_key
            assert pop_key not in cache

            # delete and __delitem__ remove keys across generations.
            assert cache.delete(delete_key, retry=True) is True
            assert cache.delete(delete_key) is False
            assert delete_key not in cache

            del cache[del_key]
            assert del_key not in cache

            assert cache.check() == []
    finally:
        shutil.rmtree(cache_directory, ignore_errors=True)


def test_shard_count_migration_inferred_layout():
    """Caches without fanout.json are understood from shard directories."""
    cache_directory = tempfile.mkdtemp(prefix='dc-migrate-old-')
    try:
        disk = dc.Disk(cache_directory)
        for key in range(40):
            index = disk.hash(key) % 8
            shard = dc.Cache(op.join(cache_directory, '%03d' % index))
            shard.set(key, key)
            shard.close()

        assert not op.exists(op.join(cache_directory, 'fanout.json'))

        with dc.FanoutCache(cache_directory, shards=16) as cache:
            assert cache._legacy_counts == (8,)
            for key in range(40):
                assert cache.get(key) == key
            assert cache.check() == []
    finally:
        shutil.rmtree(cache_directory, ignore_errors=True)


def test_shard_count_migration_corrupt_metadata():
    """A corrupt generation file falls back to directory inference."""
    cache_directory = tempfile.mkdtemp(prefix='dc-migrate-meta-')
    try:
        with dc.FanoutCache(cache_directory, shards=8) as cache:
            cache.set('a', 1)

        with open(op.join(cache_directory, 'fanout.json'), 'w') as writer:
            writer.write('{not valid json')

        with dc.FanoutCache(cache_directory, shards=16) as cache:
            assert cache._legacy_counts == (8,)
            assert cache.get('a') == 1
            assert cache.check() == []

        with open(op.join(cache_directory, 'fanout.json'), 'r') as reader:
            assert '"counts":[8,16]' in reader.read().replace(' ', '')
    finally:
        shutil.rmtree(cache_directory, ignore_errors=True)


def test_shard_count_shrink_generation():
    """Shrinking 16 -> 8 reads legacy shards beyond the active range."""
    cache_directory = tempfile.mkdtemp(prefix='dc-migrate-shrink-')
    try:
        with dc.FanoutCache(cache_directory, shards=16) as cache:
            for key in range(128):
                cache.set(key, key)

        with dc.FanoutCache(cache_directory, shards=8) as cache:
            assert cache._legacy_counts == (16,)
            for key in range(128):
                assert cache.get(key) == key
            assert len(cache) == 128
            assert cache.check() == []

        assert cache._extra_shards == {}
    finally:
        shutil.rmtree(cache_directory, ignore_errors=True)


def test_incr(cache):
    cache.incr('key', delta=3) == 3


def test_incr_timeout(cache):
    shards = mock.Mock()
    shard = mock.Mock()
    incr_func = mock.Mock()

    shards.__getitem__ = mock.Mock(side_effect=lambda key: shard)
    shard.incr = incr_func
    incr_func.side_effect = dc.Timeout

    with mock.patch.object(cache, '_shards', shards):
        assert cache.incr('key', 1) is None


def test_decr(cache):
    cache.decr('key', delta=2) == -2


def test_decr_timeout(cache):
    shards = mock.Mock()
    shard = mock.Mock()
    decr_func = mock.Mock()

    shards.__getitem__ = mock.Mock(side_effect=lambda key: shard)
    shard.decr = decr_func
    decr_func.side_effect = dc.Timeout

    with mock.patch.object(cache, '_shards', shards):
        assert cache.decr('key', 1) is None


def stress_incr(cache, limit):
    for _ in range(limit):
        cache.incr(b'key', retry=True)
        time.sleep(0.001)


def test_incr_concurrent():
    with dc.FanoutCache(shards=1, timeout=0.001) as cache:
        count = 16
        limit = 50

        threads = [
            threading.Thread(target=stress_incr, args=(cache, limit))
            for _ in range(count)
        ]

        for thread in threads:
            thread.start()

        for thread in threads:
            thread.join()

        assert cache.get(b'key') == count * limit
        cache.check()
    shutil.rmtree(cache.directory, ignore_errors=True)


def test_getsetdel(cache):
    values = [
        (None, False),
        ((None,) * 2**10, False),
        (1234, False),
        (2**512, False),
        (56.78, False),
        ('hello', False),
        ('hello' * 2**10, False),
        (b'world', False),
        (b'world' * 2**10, False),
        (io.BytesIO(b'world' * 2**10), True),
    ]

    for key, (value, file_like) in enumerate(values):
        assert cache.set(key, value, read=file_like)

    assert len(cache) == len(values)

    for key, (value, file_like) in enumerate(values):
        if file_like:
            assert cache[key] == value.getvalue()
        else:
            assert cache[key] == value

    for key, _ in enumerate(values):
        del cache[key]

    assert len(cache) == 0

    for value, (key, _) in enumerate(values):
        cache[key] = value

    assert len(cache) == len(values)

    for value, (key, _) in enumerate(values):
        assert cache[key] == value

    for _, (key, _) in enumerate(values):
        del cache[key]

    assert len(cache) == 0

    cache.check()


def test_get_timeout(cache):
    cache.set(0, 0)

    shards = mock.Mock()
    shard = mock.Mock()
    get_func = mock.Mock()

    shards.__getitem__ = mock.Mock(side_effect=lambda key: shard)
    shard.get = get_func
    get_func.side_effect = dc.Timeout

    with mock.patch.object(cache, '_shards', shards):
        assert cache.get(0) is None


def test_pop(cache):
    for num in range(100):
        cache[num] = num

    for num in range(100):
        assert cache.pop(num) == num


def test_pop_timeout(cache):
    shards = mock.Mock()
    shard = mock.Mock()
    pop_func = mock.Mock()

    shards.__getitem__ = mock.Mock(side_effect=lambda key: shard)
    shard.pop = pop_func
    pop_func.side_effect = dc.Timeout

    with mock.patch.object(cache, '_shards', shards):
        assert cache.pop(0) is None


def test_delete_timeout(cache):
    shards = mock.Mock()
    shard = mock.Mock()
    delete_func = mock.Mock()

    shards.__getitem__ = mock.Mock(side_effect=lambda key: shard)
    shard.delete = delete_func
    delete_func.side_effect = dc.Timeout

    with mock.patch.object(cache, '_shards', shards):
        assert not cache.delete(0)


def test_delitem(cache):
    cache[0] = 0
    assert cache[0] == 0
    del cache[0]


def test_delitem_keyerror(cache):
    with pytest.raises(KeyError):
        del cache[0]


def test_tag_index(cache):
    assert cache.tag_index == 0
    cache.create_tag_index()
    assert cache.tag_index == 1
    cache.drop_tag_index()
    assert cache.tag_index == 0


def test_read(cache):
    cache.set(0, b'abcd' * 2**20)
    with cache.read(0) as reader:
        assert reader is not None


def test_read_keyerror(cache):
    with pytest.raises(KeyError):
        with cache.read(0):
            pass


def test_getitem_keyerror(cache):
    with pytest.raises(KeyError):
        cache[0]


def test_expire(cache):
    cache.reset('cull_limit', 0)

    for value in range(100):
        cache.set(value, value, expire=1e-9)

    assert len(cache) == 100

    time.sleep(0.01)
    cache.reset('cull_limit', 10)

    assert cache.expire() == 100


def test_evict(cache):
    colors = ('red', 'blue', 'yellow')

    for value in range(90):
        assert cache.set(value, value, tag=colors[value % len(colors)])

    assert len(cache) == 90
    assert cache.evict('red') == 30
    assert len(cache) == 60
    assert len(cache.check()) == 0


def test_size_limit_with_files(cache):
    shards = 8
    cache.reset('cull_limit', 0)
    size_limit = 30 * cache.disk_min_file_size
    cache.reset('size_limit', size_limit)
    value = b'foo' * cache.disk_min_file_size

    for key in range(40 * shards):
        cache.set(key, value)

    assert (cache.volume() // shards) > size_limit
    cache.cull()
    assert (cache.volume() // shards) <= size_limit


def test_size_limit_with_database(cache):
    shards = 8
    cache.reset('cull_limit', 0)
    size_limit = 2 * cache.disk_min_file_size
    cache.reset('size_limit', size_limit)
    value = b'0123456789' * 10
    count = size_limit // (8 + len(value)) * shards

    for key in range(count):
        cache.set(key, value)

    assert (cache.volume() // shards) > size_limit
    cache.cull()
    assert (cache.volume() // shards) <= size_limit


def test_clear(cache):
    for value in range(100):
        cache[value] = value
    assert len(cache) == 100
    assert cache.clear() == 100
    assert len(cache) == 0
    assert len(cache.check()) == 0


def test_remove_timeout(cache):
    shard = mock.Mock()
    clear = mock.Mock()

    shard.clear = clear
    clear.side_effect = [dc.Timeout(2), 3]

    with mock.patch.object(cache, '_shards', [shard]):
        assert cache.clear() == 5


def test_reset_timeout(cache):
    shard = mock.Mock()
    reset = mock.Mock()

    shard.reset = reset
    reset.side_effect = [dc.Timeout, 0]

    with mock.patch.object(cache, '_shards', [shard]):
        assert cache.reset('blah', 1) == 0


def test_stats(cache):
    for value in range(100):
        cache[value] = value

    assert cache.stats(enable=True) == (0, 0)

    for value in range(100):
        cache[value]

    for value in range(100, 110):
        cache.get(value)

    assert cache.stats(reset=True) == (100, 10)
    assert cache.stats(enable=False) == (0, 0)

    for value in range(100):
        cache[value]

    for value in range(100, 110):
        cache.get(value)

    assert cache.stats() == (0, 0)
    assert len(cache.check()) == 0


def test_volume(cache):
    volume = sum(shard.volume() for shard in cache._shards)
    assert volume == cache.volume()


def test_iter(cache):
    for num in range(100):
        cache[num] = num
    assert set(cache) == set(range(100))


def test_iter_expire(cache):
    """Test iteration with expiration.

    Iteration does not expire keys.

    """
    cache.reset('cull_limit', 0)
    for num in range(100):
        cache.set(num, num, expire=1e-9)
    time.sleep(0.1)
    assert set(cache) == set(range(100))
    cache.expire()
    assert set(cache) == set()


def test_reversed(cache):
    for num in range(100):
        cache[num] = num
    reverse = list(reversed(cache))
    assert list(cache) == list(reversed(reverse))


def test_pickle(cache):
    for num, val in enumerate('abcde'):
        cache[val] = num

    data = pickle.dumps(cache)
    other = pickle.loads(data)

    for key in other:
        assert other[key] == cache[key]


def test_memoize(cache):
    count = 1000

    def fibiter(num):
        alpha, beta = 0, 1

        for _ in range(num):
            alpha, beta = beta, alpha + beta

        return alpha

    @cache.memoize(name='fib')
    def fibrec(num):
        if num == 0:
            return 0
        elif num == 1:
            return 1
        else:
            return fibrec(num - 1) + fibrec(num - 2)

    cache.stats(enable=True)

    for value in range(count):
        assert fibrec(value) == fibiter(value)

    hits1, misses1 = cache.stats()

    for value in range(count):
        assert fibrec(value) == fibiter(value)

    hits2, misses2 = cache.stats()

    assert hits2 == hits1 + count
    assert misses2 == misses1


def test_copy():
    cache_dir1 = tempfile.mkdtemp()

    with dc.FanoutCache(cache_dir1) as cache1:
        for count in range(10):
            cache1[count] = str(count)

        for count in range(10, 20):
            cache1[count] = str(count) * int(1e5)

    cache_dir2 = tempfile.mkdtemp()
    shutil.rmtree(cache_dir2)
    shutil.copytree(cache_dir1, cache_dir2)

    with dc.FanoutCache(cache_dir2) as cache2:
        for count in range(10):
            assert cache2[count] == str(count)

        for count in range(10, 20):
            assert cache2[count] == str(count) * int(1e5)

    shutil.rmtree(cache_dir1, ignore_errors=True)
    shutil.rmtree(cache_dir2, ignore_errors=True)


def run(command):
    print('run$ %r' % command)
    try:
        result = sp.check_output(command, stderr=sp.STDOUT)
        print(result)
    except sp.CalledProcessError as exc:
        print(exc.output)
        raise


def test_rsync():
    try:
        run(['rsync', '--version'])
    except OSError:
        return  # No rsync installed. Skip test.

    rsync_args = ['rsync', '-a', '--checksum', '--delete', '--stats']
    cache_dir1 = tempfile.mkdtemp() + os.sep
    cache_dir2 = tempfile.mkdtemp() + os.sep

    # Store some items in cache_dir1.

    with dc.FanoutCache(cache_dir1) as cache1:
        for count in range(100):
            cache1[count] = str(count)

        for count in range(100, 200):
            cache1[count] = str(count) * int(1e5)

    # Rsync cache_dir1 to cache_dir2.

    run(rsync_args + [cache_dir1, cache_dir2])

    # Validate items in cache_dir2.

    with dc.FanoutCache(cache_dir2) as cache2:
        for count in range(100):
            assert cache2[count] == str(count)

        for count in range(100, 200):
            assert cache2[count] == str(count) * int(1e5)

    # Store more items in cache_dir2.

    with dc.FanoutCache(cache_dir2) as cache2:
        for count in range(200, 300):
            cache2[count] = str(count)

        for count in range(300, 400):
            cache2[count] = str(count) * int(1e5)

    # Rsync cache_dir2 to cache_dir1.

    run(rsync_args + [cache_dir2, cache_dir1])

    # Validate items in cache_dir1.

    with dc.FanoutCache(cache_dir1) as cache1:
        for count in range(100):
            assert cache1[count] == str(count)

        for count in range(100, 200):
            assert cache1[count] == str(count) * int(1e5)

        for count in range(200, 300):
            assert cache1[count] == str(count)

        for count in range(300, 400):
            assert cache1[count] == str(count) * int(1e5)

    shutil.rmtree(cache_dir1, ignore_errors=True)
    shutil.rmtree(cache_dir2, ignore_errors=True)


class SHA256FilenameDisk(dc.Disk):
    def filename(self, key=dc.UNKNOWN, value=dc.UNKNOWN):
        filename = hashlib.sha256(key).hexdigest()[:32]
        full_path = op.join(self._directory, filename)
        return filename, full_path


def test_custom_filename_disk():
    with dc.FanoutCache(disk=SHA256FilenameDisk) as cache:
        for count in range(100, 200):
            key = str(count).encode('ascii')
            cache[key] = str(count) * int(1e5)

    disk = SHA256FilenameDisk(cache.directory)

    for count in range(100, 200):
        key = str(count).encode('ascii')
        subdir = '%03d' % (disk.hash(key) % 8)
        filename = hashlib.sha256(key).hexdigest()[:32]
        full_path = op.join(cache.directory, subdir, filename)

        with open(full_path) as reader:
            content = reader.read()
            assert content == str(count) * int(1e5)

    shutil.rmtree(cache.directory, ignore_errors=True)
