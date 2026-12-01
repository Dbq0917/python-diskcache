"""Fanout cache automatically shards keys and values."""

import contextlib as cl
import functools
import itertools as it
import json
import operator
import os
import os.path as op
import re
import sqlite3
import tempfile
import time

from .core import DEFAULT_SETTINGS, ENOVAL, Cache, Disk, Timeout
from .persistent import Deque, Index

META_FILENAME = 'fanout.json'
SHARD_DIR_PATTERN = re.compile(r'^\d{3}$')


def _infer_shard_count(directory):
    """Infer the shard count from legacy ``%03d`` shard directories."""
    try:
        names = os.listdir(directory)
    except OSError:
        return 0
    numbers = sorted(
        int(name)
        for name in names
        if SHARD_DIR_PATTERN.match(name) and op.isdir(op.join(directory, name))
    )
    if numbers and numbers == list(range(len(numbers))):
        return len(numbers)
    return 0


def _load_generation_history(directory, shards):
    """Return ordered shard-count generations recorded for `directory`.

    The active `shards` count is always the final entry. A missing or
    unreadable metadata file is tolerated by inferring the layout from the
    existing shard directories so caches created by older releases stay
    readable after a shard-count change.

    """
    meta_path = op.join(directory, META_FILENAME)
    history = []
    if op.isfile(meta_path):
        try:
            with open(meta_path, 'r', encoding='utf-8') as reader:
                data = json.load(reader)
            history = [int(count) for count in data.get('counts', ())]
        except (OSError, ValueError, TypeError):
            history = []
    if not history:
        inferred = _infer_shard_count(directory)
        if inferred:
            history = [inferred]
    if not history or history[-1] != shards:
        history.append(shards)
    return history


def _save_generation_history(directory, history):
    """Persist the shard-count generation history atomically."""
    meta_path = op.join(directory, META_FILENAME)
    temp_path = meta_path + '.tmp'
    with open(temp_path, 'w', encoding='utf-8') as writer:
        json.dump({'version': 1, 'counts': history}, writer)
    os.replace(temp_path, meta_path)


class FanoutCache:
    """Cache that shards keys and values."""

    def __init__(
        self, directory=None, shards=8, timeout=0.010, disk=Disk, **settings
    ):
        """Initialize cache instance.

        :param str directory: cache directory
        :param int shards: number of shards to distribute writes
        :param float timeout: SQLite connection timeout
        :param disk: `Disk` instance for serialization
        :param settings: any of `DEFAULT_SETTINGS`

        """
        if directory is None:
            directory = tempfile.mkdtemp(prefix='diskcache-')
        directory = str(directory)
        directory = op.expanduser(directory)
        directory = op.expandvars(directory)

        os.makedirs(directory, exist_ok=True)

        default_size_limit = DEFAULT_SETTINGS['size_limit']
        size_limit = settings.pop('size_limit', default_size_limit) / shards

        history = _load_generation_history(directory, shards)
        _save_generation_history(directory, history)

        self._count = shards
        self._directory = directory
        self._disk = disk
        self._timeout = timeout
        self._settings = settings
        self._shard_size_limit = size_limit
        self._generations = tuple(history)
        distinct_counts = tuple(dict.fromkeys(history))
        self._legacy_counts = tuple(
            count for count in reversed(distinct_counts) if count != shards
        )
        self._extra_shards = {}
        self._shards = tuple(
            Cache(
                directory=op.join(directory, '%03d' % num),
                timeout=timeout,
                disk=disk,
                size_limit=size_limit,
                **settings,
            )
            for num in range(shards)
        )
        self._hash = self._shards[0].disk.hash
        self._caches = {}
        self._deques = {}
        self._indexes = {}

    @property
    def directory(self):
        """Cache directory."""
        return self._directory

    def _route(self, key):
        """Return the active-generation shard responsible for `key`."""
        return self._shards[self._hash(key) % self._count]

    def _shard_for_generation(self, count, index):
        """Return the Cache for shard `index` of generation `count`.

        Shard directories use the ``%03d`` naming so indices within the
        active range reuse the active shard objects (the same database may
        serve both the current and a legacy routing). Legacy indices beyond
        the active shard count get a lazily opened Cache that is closed with
        the FanoutCache.

        """
        if index < self._count:
            return self._shards[index]
        cache_key = (count, index)
        shard = self._extra_shards.get(cache_key)
        if shard is None:
            shard = Cache(
                directory=op.join(self._directory, '%03d' % index),
                timeout=self._timeout,
                disk=self._disk,
                size_limit=self._shard_size_limit,
                **self._settings,
            )
            self._extra_shards[cache_key] = shard
        return shard

    def _legacy_candidates(self, key):
        """Yield legacy-generation shards that may still hold `key`."""
        digest = self._hash(key)
        for count in self._legacy_counts:
            yield self._shard_for_generation(count, digest % count)

    @staticmethod
    def _is_miss(result, flagged):
        if flagged:
            return not isinstance(result, tuple) or result[0] is ENOVAL
        return result is ENOVAL

    def _relocate(self, key, source, destination):
        """Move a live item from a legacy shard into the active shard.

        The destination write uses :meth:`Cache.add` so a concurrent update
        that already landed in the active generation is never overwritten
        with stale data. The legacy copy is removed only after the
        destination copy is confirmed readable. The move is idempotent and
        a failure leaves the legacy copy in place for a later attempt.

        """
        try:
            fetched = source.get(
                key, default=ENOVAL, expire_time=True, tag=True, retry=True
            )
        except (Timeout, sqlite3.OperationalError):
            return False
        if self._is_miss(fetched, True):
            return False

        value, expire_time, tag = fetched
        expire = None
        if expire_time is not None:
            expire = max(0.0, expire_time - time.time())

        try:
            destination.add(key, value, expire=expire, tag=tag, retry=True)
        except (Timeout, sqlite3.OperationalError):
            return False
        try:
            confirmed = key in destination
        except (Timeout, sqlite3.OperationalError):
            return False
        if not confirmed:
            return False

        try:
            source.delete(key, retry=True)
        except (Timeout, sqlite3.OperationalError):
            return False
        return True

    def _purge_legacy(self, key, destination):
        """Delete stale copies of `key` from older generations.

        A read-only membership check precedes the delete so steady-state
        writes avoid taking write locks on legacy shard databases.

        """
        for shard in self._legacy_candidates(key):
            if shard is destination:
                continue
            try:
                if key in shard:
                    shard.delete(key, retry=False)
            except (Timeout, sqlite3.OperationalError):
                pass

    def _ensure_current(self, key, destination):
        """Relocate `key` from a legacy generation when absent actively."""
        if not self._legacy_counts:
            return
        try:
            if key in destination:
                return
        except (Timeout, sqlite3.OperationalError):
            return
        for source in self._legacy_candidates(key):
            if source is destination:
                continue
            try:
                if key in source:
                    self._relocate(key, source, destination)
                    return
            except (Timeout, sqlite3.OperationalError):
                continue

    def __getattr__(self, name):
        safe_names = {'timeout', 'disk'}
        valid_name = name in DEFAULT_SETTINGS or name in safe_names
        assert valid_name, 'cannot access {} in cache shard'.format(name)
        return getattr(self._shards[0], name)

    @cl.contextmanager
    def transact(self, retry=True):
        """Context manager to perform a transaction by locking the cache.

        While the cache is locked, no other write operation is permitted.
        Transactions should therefore be as short as possible. Read and write
        operations performed in a transaction are atomic. Read operations may
        occur concurrent to a transaction.

        Transactions may be nested and may not be shared between threads.

        Blocks until transactions are held on all cache shards by retrying as
        necessary.

        >>> cache = FanoutCache()
        >>> with cache.transact():  # Atomically increment two keys.
        ...     _ = cache.incr('total', 123.4)
        ...     _ = cache.incr('count', 1)
        >>> with cache.transact():  # Atomically calculate average.
        ...     average = cache['total'] / cache['count']
        >>> average
        123.4

        :return: context manager for use in `with` statement

        """
        assert retry, 'retry must be True in FanoutCache'
        with cl.ExitStack() as stack:
            for shard in self._shards:
                shard_transaction = shard.transact(retry=True)
                stack.enter_context(shard_transaction)
            yield

    def set(self, key, value, expire=None, read=False, tag=None, retry=False):
        """Set `key` and `value` item in cache.

        When `read` is `True`, `value` should be a file-like object opened
        for reading in binary mode.

        If database timeout occurs then fails silently unless `retry` is set to
        `True` (default `False`).

        :param key: key for item
        :param value: value for item
        :param float expire: seconds until the key expires
            (default None, no expiry)
        :param bool read: read value as raw bytes from file (default False)
        :param str tag: text to associate with key (default None)
        :param bool retry: retry if database timeout occurs (default False)
        :return: True if item was set

        """
        shard = self._route(key)
        try:
            result = shard.set(key, value, expire, read, tag, retry)
        except Timeout:
            return False
        self._purge_legacy(key, shard)
        return result

    def __setitem__(self, key, value):
        """Set `key` and `value` item in cache.

        Calls :func:`FanoutCache.set` internally with `retry` set to `True`.

        :param key: key for item
        :param value: value for item

        """
        self.set(key, value, retry=True)

    def touch(self, key, expire=None, retry=False):
        """Touch `key` in cache and update `expire` time.

        If database timeout occurs then fails silently unless `retry` is set to
        `True` (default `False`).

        :param key: key for item
        :param float expire: seconds until the key expires
            (default None, no expiry)
        :param bool retry: retry if database timeout occurs (default False)
        :return: True if key was touched

        """
        shard = self._route(key)
        self._ensure_current(key, shard)
        try:
            return shard.touch(key, expire, retry)
        except Timeout:
            return False

    def add(self, key, value, expire=None, read=False, tag=None, retry=False):
        """Add `key` and `value` item to cache.

        Similar to `set`, but only add to cache if key not present.

        This operation is atomic. Only one concurrent add operation for given
        key from separate threads or processes will succeed.

        When `read` is `True`, `value` should be a file-like object opened
        for reading in binary mode.

        If database timeout occurs then fails silently unless `retry` is set to
        `True` (default `False`).

        :param key: key for item
        :param value: value for item
        :param float expire: seconds until the key expires
            (default None, no expiry)
        :param bool read: read value as bytes from file (default False)
        :param str tag: text to associate with key (default None)
        :param bool retry: retry if database timeout occurs (default False)
        :return: True if item was added

        """
        shard = self._route(key)
        for legacy in self._legacy_candidates(key):
            if legacy is shard:
                continue
            try:
                legacy_present = key in legacy
            except (Timeout, sqlite3.OperationalError):
                legacy_present = False
            if legacy_present:
                # The key already exists in an older generation. Add keeps
                # its no-overwrite semantics and lazily relocates the item.
                self._relocate(key, legacy, shard)
                return False
        try:
            added = shard.add(key, value, expire, read, tag, retry)
        except Timeout:
            return False
        if added:
            self._purge_legacy(key, shard)
        return added

    def incr(self, key, delta=1, default=0, retry=False):
        """Increment value by delta for item with key.

        If key is missing and default is None then raise KeyError. Else if key
        is missing and default is not None then use default for value.

        Operation is atomic. All concurrent increment operations will be
        counted individually.

        Assumes value may be stored in a SQLite column. Most builds that target
        machines with 64-bit pointer widths will support 64-bit signed
        integers.

        If database timeout occurs then fails silently unless `retry` is set to
        `True` (default `False`).

        :param key: key for item
        :param int delta: amount to increment (default 1)
        :param int default: value if key is missing (default 0)
        :param bool retry: retry if database timeout occurs (default False)
        :return: new value for item on success else None
        :raises KeyError: if key is not found and default is None

        """
        shard = self._route(key)
        self._ensure_current(key, shard)
        try:
            return shard.incr(key, delta, default, retry)
        except Timeout:
            return None

    def decr(self, key, delta=1, default=0, retry=False):
        """Decrement value by delta for item with key.

        If key is missing and default is None then raise KeyError. Else if key
        is missing and default is not None then use default for value.

        Operation is atomic. All concurrent decrement operations will be
        counted individually.

        Unlike Memcached, negative values are supported. Value may be
        decremented below zero.

        Assumes value may be stored in a SQLite column. Most builds that target
        machines with 64-bit pointer widths will support 64-bit signed
        integers.

        If database timeout occurs then fails silently unless `retry` is set to
        `True` (default `False`).

        :param key: key for item
        :param int delta: amount to decrement (default 1)
        :param int default: value if key is missing (default 0)
        :param bool retry: retry if database timeout occurs (default False)
        :return: new value for item on success else None
        :raises KeyError: if key is not found and default is None

        """
        shard = self._route(key)
        self._ensure_current(key, shard)
        try:
            return shard.decr(key, delta, default, retry)
        except Timeout:
            return None

    def get(
        self,
        key,
        default=None,
        read=False,
        expire_time=False,
        tag=False,
        retry=False,
    ):
        """Retrieve value from cache. If `key` is missing, return `default`.

        If database timeout occurs then returns `default` unless `retry` is set
        to `True` (default `False`).

        :param key: key for item
        :param default: return value if key is missing (default None)
        :param bool read: if True, return file handle to value
            (default False)
        :param float expire_time: if True, return expire_time in tuple
            (default False)
        :param tag: if True, return tag in tuple (default False)
        :param bool retry: retry if database timeout occurs (default False)
        :return: value for item if key is found else default

        """
        destination = self._route(key)
        flagged = expire_time or tag
        candidates = [destination]
        candidates.extend(self._legacy_candidates(key))

        for position, shard in enumerate(candidates):
            try:
                result = shard.get(key, ENOVAL, read, expire_time, tag, retry)
            except (Timeout, sqlite3.OperationalError):
                continue
            if self._is_miss(result, flagged):
                continue

            if read:
                return result
            if position == 0:
                # The active generation already has the item; converge any
                # duplicate left behind by an interrupted relocation.
                self._purge_legacy(key, destination)
            else:
                # Found in an older generation: serve it and incrementally
                # move it into the active shard (lazy, per-key, no scan).
                self._relocate(key, shard, destination)
            return result

        if flagged:
            if expire_time and tag:
                return (default, None, None)
            return (default, None)
        return default

    def __getitem__(self, key):
        """Return corresponding value for `key` from cache.

        Calls :func:`FanoutCache.get` internally with `retry` set to `True`.

        :param key: key for item
        :return: value for item
        :raises KeyError: if key is not found

        """
        value = self.get(key, default=ENOVAL, retry=True)
        if value is ENOVAL:
            raise KeyError(key)
        return value

    def read(self, key):
        """Return file handle corresponding to `key` from cache.

        :param key: key for item
        :return: file open for reading in binary mode
        :raises KeyError: if key is not found

        """
        handle = self.get(key, default=ENOVAL, read=True, retry=True)
        if handle is ENOVAL:
            raise KeyError(key)
        return handle

    def __contains__(self, key):
        """Return `True` if `key` matching item is found in cache.

        :param key: key for item
        :return: True if key is found

        """
        destination = self._route(key)
        try:
            if key in destination:
                return True
        except (Timeout, sqlite3.OperationalError):
            pass
        for shard in self._legacy_candidates(key):
            if shard is destination:
                continue
            try:
                if key in shard:
                    return True
            except (Timeout, sqlite3.OperationalError):
                continue
        return False

    def pop(
        self, key, default=None, expire_time=False, tag=False, retry=False
    ):  # noqa: E501
        """Remove corresponding item for `key` from cache and return value.

        If `key` is missing, return `default`.

        Operation is atomic. Concurrent operations will be serialized.

        If database timeout occurs then fails silently unless `retry` is set to
        `True` (default `False`).

        :param key: key for item
        :param default: return value if key is missing (default None)
        :param float expire_time: if True, return expire_time in tuple
            (default False)
        :param tag: if True, return tag in tuple (default False)
        :param bool retry: retry if database timeout occurs (default False)
        :return: value for item if key is found else default

        """
        shard = self._route(key)
        flagged = expire_time or tag

        try:
            result = shard.pop(key, ENOVAL, expire_time, tag, retry)
        except Timeout:
            result = ENOVAL

        if not self._is_miss(result, flagged):
            self._purge_legacy(key, shard)
            return result

        for legacy in self._legacy_candidates(key):
            if legacy is shard:
                continue
            try:
                result = legacy.pop(key, ENOVAL, expire_time, tag, retry)
            except Timeout:
                continue
            if not self._is_miss(result, flagged):
                return result

        if flagged:
            if expire_time and tag:
                return (default, None, None)
            return (default, None)
        return default

    def delete(self, key, retry=False):
        """Delete corresponding item for `key` from cache.

        Missing keys are ignored.

        If database timeout occurs then fails silently unless `retry` is set to
        `True` (default `False`).

        :param key: key for item
        :param bool retry: retry if database timeout occurs (default False)
        :return: True if item was deleted

        """
        shard = self._route(key)
        try:
            deleted = shard.delete(key, retry)
        except Timeout:
            return False
        for legacy in self._legacy_candidates(key):
            if legacy is shard:
                continue
            try:
                if legacy.delete(key, retry):
                    deleted = True
            except Timeout:
                pass
        return deleted

    def __delitem__(self, key):
        """Delete corresponding item for `key` from cache.

        Calls :func:`FanoutCache.delete` internally with `retry` set to `True`.

        :param key: key for item
        :raises KeyError: if key is not found

        """
        if not self.delete(key, retry=True):
            raise KeyError(key)

    def check(self, fix=False, retry=False):
        """Check database and file system consistency.

        Intended for use in testing and post-mortem error analysis.

        While checking the cache table for consistency, a writer lock is held
        on the database. The lock blocks other cache clients from writing to
        the database. For caches with many file references, the lock may be
        held for a long time. For example, local benchmarking shows that a
        cache with 1,000 file references takes ~60ms to check.

        If database timeout occurs then fails silently unless `retry` is set to
        `True` (default `False`).

        :param bool fix: correct inconsistencies
        :param bool retry: retry if database timeout occurs (default False)
        :return: list of warnings
        :raises Timeout: if database timeout occurs

        """
        warnings = (shard.check(fix, retry) for shard in self._shards)
        return functools.reduce(operator.iadd, warnings, [])

    def expire(self, retry=False):
        """Remove expired items from cache.

        If database timeout occurs then fails silently unless `retry` is set to
        `True` (default `False`).

        :param bool retry: retry if database timeout occurs (default False)
        :return: count of items removed

        """
        return self._remove('expire', args=(time.time(),), retry=retry)

    def create_tag_index(self):
        """Create tag index on cache database.

        Better to initialize cache with `tag_index=True` than use this.

        :raises Timeout: if database timeout occurs

        """
        for shard in self._shards:
            shard.create_tag_index()

    def drop_tag_index(self):
        """Drop tag index on cache database.

        :raises Timeout: if database timeout occurs

        """
        for shard in self._shards:
            shard.drop_tag_index()

    def evict(self, tag, retry=False):
        """Remove items with matching `tag` from cache.

        If database timeout occurs then fails silently unless `retry` is set to
        `True` (default `False`).

        :param str tag: tag identifying items
        :param bool retry: retry if database timeout occurs (default False)
        :return: count of items removed

        """
        return self._remove('evict', args=(tag,), retry=retry)

    def cull(self, retry=False):
        """Cull items from cache until volume is less than size limit.

        If database timeout occurs then fails silently unless `retry` is set to
        `True` (default `False`).

        :param bool retry: retry if database timeout occurs (default False)
        :return: count of items removed

        """
        return self._remove('cull', retry=retry)

    def clear(self, retry=False):
        """Remove all items from cache.

        If database timeout occurs then fails silently unless `retry` is set to
        `True` (default `False`).

        :param bool retry: retry if database timeout occurs (default False)
        :return: count of items removed

        """
        return self._remove('clear', retry=retry)

    def _remove(self, name, args=(), retry=False):
        total = 0
        for shard in self._shards:
            method = getattr(shard, name)
            while True:
                try:
                    count = method(*args, retry=retry)
                    total += count
                except Timeout as timeout:
                    total += timeout.args[0]
                else:
                    break
        return total

    def stats(self, enable=True, reset=False):
        """Return cache statistics hits and misses.

        :param bool enable: enable collecting statistics (default True)
        :param bool reset: reset hits and misses to 0 (default False)
        :return: (hits, misses)

        """
        results = [shard.stats(enable, reset) for shard in self._shards]
        total_hits = sum(hits for hits, _ in results)
        total_misses = sum(misses for _, misses in results)
        return total_hits, total_misses

    def volume(self):
        """Return estimated total size of cache on disk.

        :return: size in bytes

        """
        return sum(shard.volume() for shard in self._shards)

    def close(self):
        """Close database connection."""
        for shard in self._shards:
            shard.close()
        for shard in self._extra_shards.values():
            shard.close()
        self._extra_shards.clear()
        self._caches.clear()
        self._deques.clear()
        self._indexes.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        self.close()

    def __getstate__(self):
        return (self._directory, self._count, self.timeout, type(self.disk))

    def __setstate__(self, state):
        self.__init__(*state)

    def __iter__(self):
        """Iterate keys in cache including expired items."""
        iterators = (iter(shard) for shard in self._shards)
        return it.chain.from_iterable(iterators)

    def __reversed__(self):
        """Reverse iterate keys in cache including expired items."""
        iterators = (reversed(shard) for shard in reversed(self._shards))
        return it.chain.from_iterable(iterators)

    def __len__(self):
        """Count of items in cache including expired items."""
        return sum(len(shard) for shard in self._shards)

    def reset(self, key, value=ENOVAL):
        """Reset `key` and `value` item from Settings table.

        If `value` is not given, it is reloaded from the Settings
        table. Otherwise, the Settings table is updated.

        Settings attributes on cache objects are lazy-loaded and
        read-only. Use `reset` to update the value.

        Settings with the ``sqlite_`` prefix correspond to SQLite
        pragmas. Updating the value will execute the corresponding PRAGMA
        statement.

        :param str key: Settings key for item
        :param value: value for item (optional)
        :return: updated value for item

        """
        for shard in self._shards:
            while True:
                try:
                    result = shard.reset(key, value)
                except Timeout:
                    pass
                else:
                    break
        return result

    def cache(self, name, timeout=60, disk=None, **settings):
        """Return Cache with given `name` in subdirectory.

        If disk is none (default), uses the fanout cache disk.

        >>> fanout_cache = FanoutCache()
        >>> cache = fanout_cache.cache('test')
        >>> cache.set('abc', 123)
        True
        >>> cache.get('abc')
        123
        >>> len(cache)
        1
        >>> cache.delete('abc')
        True

        :param str name: subdirectory name for Cache
        :param float timeout: SQLite connection timeout
        :param disk: Disk type or subclass for serialization
        :param settings: any of DEFAULT_SETTINGS
        :return: Cache with given name

        """
        _caches = self._caches

        try:
            return _caches[name]
        except KeyError:
            parts = name.split('/')
            directory = op.join(self._directory, 'cache', *parts)
            temp = Cache(
                directory=directory,
                timeout=timeout,
                disk=self._disk if disk is None else Disk,
                **settings,
            )
            _caches[name] = temp
            return temp

    def deque(self, name, maxlen=None):
        """Return Deque with given `name` in subdirectory.

        >>> cache = FanoutCache()
        >>> deque = cache.deque('test')
        >>> deque.extend('abc')
        >>> deque.popleft()
        'a'
        >>> deque.pop()
        'c'
        >>> len(deque)
        1

        :param str name: subdirectory name for Deque
        :param maxlen: max length (default None, no max)
        :return: Deque with given name

        """
        _deques = self._deques

        try:
            return _deques[name]
        except KeyError:
            parts = name.split('/')
            directory = op.join(self._directory, 'deque', *parts)
            cache = Cache(
                directory=directory,
                disk=self._disk,
                eviction_policy='none',
            )
            deque = Deque.fromcache(cache, maxlen=maxlen)
            _deques[name] = deque
            return deque

    def index(self, name):
        """Return Index with given `name` in subdirectory.

        >>> cache = FanoutCache()
        >>> index = cache.index('test')
        >>> index['abc'] = 123
        >>> index['def'] = 456
        >>> index['ghi'] = 789
        >>> index.popitem()
        ('ghi', 789)
        >>> del index['abc']
        >>> len(index)
        1
        >>> index['def']
        456

        :param str name: subdirectory name for Index
        :return: Index with given name

        """
        _indexes = self._indexes

        try:
            return _indexes[name]
        except KeyError:
            parts = name.split('/')
            directory = op.join(self._directory, 'index', *parts)
            cache = Cache(
                directory=directory,
                disk=self._disk,
                eviction_policy='none',
            )
            index = Index.fromcache(cache)
            _indexes[name] = index
            return index


FanoutCache.memoize = Cache.memoize  # type: ignore
