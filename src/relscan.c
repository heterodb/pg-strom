/*
 * relscan.c
 *
 * Routines related to outer relation scan
 * ----
 * Copyright 2011-2026 (C) KaiGai Kohei <kaigai@kaigai.gr.jp>
 * Copyright 2014-2026 (C) PG-Strom Developers Team
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the PostgreSQL License.
 */
#include "pg_strom.h"

/* ----------------------------------------------------------------
 *
 * Routines to support optimization / path or plan construction
 *
 * ----------------------------------------------------------------
 */
Bitmapset *
pickup_outer_referenced(PlannerInfo *root,
						RelOptInfo *base_rel)
{
	Bitmapset  *referenced = NULL;
	ListCell   *lc;
	int			j, k;

	if (base_rel->reloptkind == RELOPT_BASEREL)
	{
		for (j=Max(base_rel->min_attr,0); j <= base_rel->max_attr; j++)
		{
			Bitmapset  *needed = base_rel->attr_needed[j - base_rel->min_attr];

			if (!bms_is_empty(needed))
			{
				k = j - FirstLowInvalidHeapAttributeNumber;
				referenced = bms_add_member(referenced, k);
			}
		}
	}
	else if (base_rel->reloptkind == RELOPT_OTHER_MEMBER_REL)
	{
		AppendRelInfo *apinfo = root->append_rel_array[base_rel->relid];
		RelOptInfo *parent_rel = root->simple_rel_array[apinfo->parent_relid];
		Bitmapset  *parent_refs = pickup_outer_referenced(root, parent_rel);

		for (k = bms_next_member(parent_refs, -1);
			 k >= 0;
			 k = bms_next_member(parent_refs, k))
		{
			j = k + FirstLowInvalidHeapAttributeNumber;
			if (j <= 0)
				referenced = bms_add_member(referenced, k);
			else if (j > list_length(apinfo->translated_vars))
			   elog(ERROR, "Bug? column reference out of range");
			else
			{
				Expr   *expr = list_nth(apinfo->translated_vars, j-1);

				if (IsA(expr, Var))
				{
					Var	   *var = (Var *)expr;

					j = var->varattno - FirstLowInvalidHeapAttributeNumber;
					referenced = bms_add_member(referenced, j);
				}
				else
				{
					/*
					 * translated_vars is not always a simple Var-to-Var mapping.
					 * In particular, appendrel children coming from pulled-up
					 * subqueries (e.g., UNION ALL) may have arbitrary
					 * expressions here.
					 *
					 * Since we need a direct child attribute reference, treat
					 * non-Var entries as incompatible and skip them.
					 */
					List   *varsList = pull_vars_of_level((Node *)expr, 0);

					foreach (lc, varsList)
					{
						Var	   *var = lfirst(lc);

						j = var->varattno - FirstLowInvalidHeapAttributeNumber;
						referenced = bms_add_member(referenced, j);
					}
				}
			}
		}
	}
	else
	{
		elog(ERROR, "Bug? outer relation is not a simple relation");
	}
	return referenced;
}

Cost
disk_cost_postgresql_heap(PlannerInfo *root,
						  RelOptInfo *baserel,
						  double *p_setup_cost)
{
	double		num_pages = (double)baserel->pages;
	double		spc_seq_page_cost;
	double		spc_rand_page_cost;
	double		avg_seq_page_cost;
	IndexOptInfo *brin_opt;
	List	   *brin_conds = NIL;
	List	   *brin_quals = NIL;
	int64_t		brin_npages = 0;

	get_tablespace_page_costs(baserel->reltablespace,
							  &spc_rand_page_cost,
							  &spc_seq_page_cost);
	if (GetOptimalGpuForBaseRel(root, baserel) != 0UL)
	{
		/* assume GPU-Direct SQL is available */
		avg_seq_page_cost = spc_seq_page_cost * (1.0 - baserel->allvisfrac) +
			pgstrom_gpu_direct_seq_page_cost * baserel->allvisfrac;
	}
	else
	{
		/* elsewhere, use PostgreSQL's storage layer */
		avg_seq_page_cost = spc_seq_page_cost;
	}
	/* discount number of pages if BRIN-index available */
	brin_opt = pgstromTryFindBrinIndex(root,
									   baserel,
									   &brin_conds,
									   &brin_quals,
									   &brin_npages);
	if (brin_opt)
	{
		num_pages = Min(num_pages, brin_npages);
		*p_setup_cost += cost_brin_bitmap_build(root,
												baserel,
												brin_opt,
												brin_quals);
	}
	return avg_seq_page_cost * num_pages;
}

/* ----------------------------------------------------------------
 *
 * Routines to setup kern_data_store
 *
 * ----------------------------------------------------------------
 */
int
count_num_of_subfields(Oid type_oid)
{
	TypeCacheEntry *tcache;
	int		j, count = 0;

	tcache = lookup_type_cache(type_oid, TYPECACHE_TUPDESC);
	if (OidIsValid(tcache->typelem) && tcache->typlen == -1)
	{
		/* array type */
		count = 1 + count_num_of_subfields(tcache->typelem);
	}
	else if (tcache->tupDesc)
	{
		/* composite type */
		TupleDesc	tupdesc = tcache->tupDesc;

		for (j=0; j < tupdesc->natts; j++)
		{
			Form_pg_attribute attr = TupleDescAttr(tupdesc, j);

			if (attr->attisdropped)
				continue;
			count += 1 + count_num_of_subfields(attr->atttypid);
		}
	}
	return count;
}

static void
__setup_kern_colmeta(kern_data_store *kds,
					 int column_index,
					 const char *attname,
					 int attnum,
					 bool attbyval,
					 char attalign,
					 int16 attlen,
					 Oid atttypid,
					 int atttypmod,
					 int *p_attcacheoff)
{
	kern_colmeta   *cmeta = &kds->colmeta[column_index];
	devtype_info   *dtype;
	TypeCacheEntry *tcache;

	memset(cmeta, 0, sizeof(kern_colmeta));
	cmeta->attbyval	= attbyval;
	cmeta->attalign	= typealign_get_width(attalign);
	cmeta->attlen	= attlen;
	if (attlen == 0 || attlen < -1)
		elog(ERROR, "attribute %s has unexpected length (%d)", attname, attlen);
	else if (attlen == -1)
		kds->has_varlena = true;
	cmeta->attnum	= attnum;

	if (!p_attcacheoff || *p_attcacheoff < 0)
		cmeta->attcacheoff = -1;
	else if (attlen > 0)
	{
		cmeta->attcacheoff = att_align_nominal(*p_attcacheoff, attalign);
		*p_attcacheoff = cmeta->attcacheoff + attlen;
	}
	else if (attlen == -1)
	{
		/*
		 * Note that attcacheoff is also available on varlena datum
		 * only if it appeared at the first, and its offset is aligned.
		 * Elsewhere, we cannot utilize the attcacheoff for varlena
		 */
		uint32_t	__off = att_align_nominal(*p_attcacheoff, attalign);

		if (*p_attcacheoff == __off)
			cmeta->attcacheoff = __off;
		else
			cmeta->attcacheoff = -1;
		*p_attcacheoff = -1;
	}
	else
	{
		cmeta->attcacheoff = *p_attcacheoff = -1;
	}
	cmeta->atttypid = atttypid;
	cmeta->atttypmod = atttypmod;
	strncpy(cmeta->attname, attname, NAMEDATALEN);

	if (!OidIsValid(atttypid) ||
		!(tcache = lookup_type_cache(atttypid, TYPECACHE_TUPDESC)))
	{
		/* corner case: column might be already dropped */
		cmeta->atttypkind = TYPE_KIND__NULL;
	}
	else if (OidIsValid(tcache->typelem) && tcache->typlen == -1)
	{
		/* array type */
		char		elem_name[NAMEDATALEN+10];
		int16		elem_len;
		bool		elem_byval;
		char		elem_align;

		cmeta->atttypkind = TYPE_KIND__ARRAY;
		cmeta->idx_subattrs = kds->nr_colmeta++;
		cmeta->num_subattrs = 1;

		snprintf(elem_name, sizeof(elem_name), "__%s", attname);
		get_typlenbyvalalign(tcache->typelem,
							 &elem_len,
							 &elem_byval,
							 &elem_align);
		__setup_kern_colmeta(kds,
							 cmeta->idx_subattrs,
							 elem_name,			/* attname */
							 1,					/* attnum */
							 elem_byval,		/* attbyval */
							 elem_align,		/* attalign */
							 elem_len,			/* attlen */
							 tcache->typelem,	/* atttypid */
							 -1,				/* atttypmod */
							 NULL);				/* attcacheoff */
	}
	else if (tcache->tupDesc)
	{
		/* composite type */
		TupleDesc	tupdesc = tcache->tupDesc;
		int			j, attcacheoff = -1;

		cmeta->atttypkind = TYPE_KIND__COMPOSITE;
		cmeta->idx_subattrs = kds->nr_colmeta;
		cmeta->num_subattrs = tupdesc->natts;
		kds->nr_colmeta += tupdesc->natts;

		for (j=0; j < tupdesc->natts; j++)
		{
			Form_pg_attribute attr = TupleDescAttr(tupdesc, j);

			__setup_kern_colmeta(kds,
								 cmeta->idx_subattrs + j,
								 NameStr(attr->attname),
								 attr->attnum,
								 attr->attbyval,
								 attr->attalign,
								 attr->attlen,
								 attr->atttypid,
								 attr->atttypmod,
								 &attcacheoff);
		}
	}
	else
	{
		switch (tcache->typtype)
		{
			case TYPTYPE_BASE:
				cmeta->atttypkind = TYPE_KIND__BASE;
				break;
			case TYPTYPE_DOMAIN:
				cmeta->atttypkind = TYPE_KIND__DOMAIN;
				break;
			case TYPTYPE_ENUM:
				cmeta->atttypkind = TYPE_KIND__ENUM;
				break;
			case TYPTYPE_PSEUDO:
				cmeta->atttypkind = TYPE_KIND__PSEUDO;
				break;
			case TYPTYPE_RANGE:
				cmeta->atttypkind = TYPE_KIND__RANGE;
				break;
			default:
				elog(ERROR, "Unexpected typtype ('%c')", tcache->typtype);
				break;
		}
	}
	/*
	 * for the reverse references to KDS
	 */
	dtype = pgstrom_devtype_lookup(atttypid);
	if (dtype)
		cmeta->dtype_sizeof = dtype->type_sizeof;
	cmeta->kds_format = kds->format;
	cmeta->kds_offset = (char *)cmeta - (char *)kds;
}

size_t
setup_kern_data_store(kern_data_store *kds,
					  TupleDesc tupdesc,
					  size_t length,
					  char format)
{
	int		attcacheoff = -1;
	size_t	head_sz;

	/*
	 * lp_items[] is declared as uint32 (and uint64 has no benefit because
	 * PGSTROM_CHUNK_SIZE is much smaller), so BLOCK format length must be
	 * 32bit range.
	 */
	Assert(format != KDS_FORMAT_BLOCK || length < UINT_MAX);

	memset(kds, 0, offsetof(kern_data_store, colmeta));
	kds->length		= length;
	kds->usage		= 0;
	kds->nitems		= 0;
	kds->ncols		= tupdesc->natts;
	kds->format		= format;
	kds->tdhasoid	= false;	/* PG12 removed 'oid' system column */
	kds->tdtypeid	= tupdesc->tdtypeid;
	kds->tdtypmod	= tupdesc->tdtypmod;
	kds->table_oid	= InvalidOid;	/* to be set by the caller */
	kds->hash_nslots = 0;			/* to be set by the caller, if any */
	kds->nr_colmeta	= tupdesc->natts;
	if (format == KDS_FORMAT_ROW  ||
		format == KDS_FORMAT_HASH ||
		format == KDS_FORMAT_BLOCK)
		attcacheoff = 0;

	for (int j=0; j < tupdesc->natts; j++)
	{
		Form_pg_attribute attr = TupleDescAttr(tupdesc, j);

		__setup_kern_colmeta(kds, j,
							 NameStr(attr->attname),
							 attr->attnum,
							 attr->attbyval,
							 attr->attalign,
							 attr->attlen,
							 attr->atttypid,
							 attr->atttypmod,
							 &attcacheoff);
	}
	/* assign missing values if any */
	head_sz = MAXALIGN(offsetof(kern_data_store,
								colmeta[kds->nr_colmeta]));
	if (tupdesc->constr)
	{
		for (int j=0; j < tupdesc->natts; j++)
		{
			Form_pg_attribute attr = TupleDescAttr(tupdesc, j);
			Datum	datum;
			bool	isnull;

			if (attr->attisdropped)
				continue;
			datum = getmissingattr(tupdesc, j+1, &isnull);
			if (!isnull)
			{
				kds->colmeta[j].missing_value = head_sz;
				if (attr->attlen > 0)
				{
					memcpy((char *)kds + head_sz, &datum, attr->attlen);
					head_sz += MAXALIGN(attr->attlen);
				}
				else if (attr->attlen == -1)
				{
					void   *ptr = DatumGetPointer(datum);
					int		sz = VARSIZE_ANY(ptr);
					memcpy((char *)kds + head_sz, ptr, sz);
					head_sz += MAXALIGN(sz);
				}
				else
				{
					elog(ERROR, "unexpected attlen=%d for type '%s' of '%s'",
						 attr->attlen,
						 format_type_be(attr->atttypid),
						 NameStr(attr->attname));
				}
			}
		}
	}
	kds->head_sz = head_sz;
	return head_sz;
}

/*
 * estimate_kern_data_store
 *
 * NOTE: This function estimates required buffer size for the KDS that
 *       follows the given TupleDesc, but may not be exact size.
 *       setup_kern_data_store() shall return exact header size.
 */
size_t
estimate_kern_data_store(TupleDesc tupdesc)
{
	int		j, nr_colmeta = tupdesc->natts;
	size_t	extra_sz = 0;

	for (j=0; j < tupdesc->natts; j++)
	{
		Form_pg_attribute attr = TupleDescAttr(tupdesc, j);
		Datum	datum;
		bool	isnull;

		if (attr->attisdropped)
			continue;
		datum = getmissingattr(tupdesc, j+1, &isnull);
		if (!isnull)
		{
			if (attr->attlen > 0)
				extra_sz += MAXALIGN(attr->attlen);
			else if (attr->attlen == -1)
				extra_sz += MAXALIGN(VARSIZE_ANY(DatumGetPointer(datum)));
			else
				elog(ERROR, "unexpected attlen=%d for type '%s' of '%s'",
					 attr->attlen,
					 format_type_be(attr->atttypid),
					 NameStr(attr->attname));
		}
		nr_colmeta += count_num_of_subfields(attr->atttypid);
	}
	return MAXALIGN(offsetof(kern_data_store, colmeta[nr_colmeta])) + extra_sz;
}

/* ----------------------------------------------------------------
 *
 * Routines to load chunks from storage
 *
 * ----------------------------------------------------------------
 */
#define __XCMD_KDS_SRC_OFFSET(buf)							\
	(((XpuCommand *)((buf)->data))->u.task.kds_src_offset)
#define __XCMD_GET_KDS_SRC(buf)								\
	((kern_data_store *)((buf)->data + __XCMD_KDS_SRC_OFFSET(buf)))

static void
__relScanDirectCachedBlock(pgstromTaskState *pts,
						   pgstromTaskScanState *ptss,
						   BlockNumber block_num)
{
	Relation	relation = ptss->scan_rel;
	EState	   *estate = pts->css.ss.ps.state;
	Snapshot	snapshot = estate->es_snapshot;
	BufferAccessStrategy hscan_strategy;
	kern_data_store *kds;
	Buffer		buffer;
	Page		spage;
	Page		dpage;
	bool		has_valid_tuples = false;

	/*
	 * Load the source buffer with synchronous read
	 */
	if (!pts->hscan_strategy)
	{
		MemoryContext	oldcxt = MemoryContextSwitchTo(estate->es_query_cxt);
		pts->hscan_strategy = GetAccessStrategy(BAS_BULKREAD);
		MemoryContextSwitchTo(oldcxt);
	}
	hscan_strategy = pts->hscan_strategy;

	buffer = ReadBufferExtended(relation,
								MAIN_FORKNUM,
								block_num,
								RBM_NORMAL,
								hscan_strategy);
	/* prune the old items, if any */
	heap_page_prune_opt(relation, buffer, &ptss->heap_vm_buffer, true);
	/* let's check tuples visibility for each */
	LockBuffer(buffer, BUFFER_LOCK_SHARE);
	spage = (Page) BufferGetPage(buffer);
	appendBinaryStringInfo(&pts->xcmd_buf, (const char *)spage, BLCKSZ);

	kds = __XCMD_GET_KDS_SRC(&pts->xcmd_buf);
	dpage = (Page) KDS_BLOCK_PGPAGE(kds, kds->block_nloaded);
	Assert(dpage >= pts->xcmd_buf.data &&
		   dpage + BLCKSZ <= pts->xcmd_buf.data + pts->xcmd_buf.len);
	KDS_BLOCK_BLCKNR(kds, kds->block_nloaded) = block_num;

	/*
	 * Logic is almost equivalent as heapgetpage() doing.
	 * We have to invalidate tuples prior to GPU kernel
	 * execution, if not all-visible.
	 */
	if (!PageIsAllVisible(spage) || snapshot->takenDuringRecovery)
	{
		int		lines = PageGetMaxOffsetNumber(spage);
		ItemId	lpp;
		OffsetNumber lineoff;

		Assert(lines == PageGetMaxOffsetNumber(dpage));
		for (lineoff = FirstOffsetNumber, lpp = PageGetItemId(spage, lineoff);
			 lineoff <= lines;
			 lineoff++, lpp++)
		{
			HeapTupleData htup;
			bool	valid;

			if (!ItemIdIsNormal(lpp))
				continue;
			htup.t_tableOid = RelationGetRelid(relation);
			htup.t_data = (HeapTupleHeader) PageGetItem((Page) spage, lpp);
			Assert((((uintptr_t)htup.t_data - (uintptr_t)spage) & 7) == 0);
			htup.t_len = ItemIdGetLength(lpp);
			ItemPointerSet(&htup.t_self, block_num, lineoff);

			valid = HeapTupleSatisfiesVisibility(&htup, snapshot, buffer);
			HeapCheckForSerializableConflictOut(valid, relation, &htup,
												buffer, snapshot);
			if (valid)
				has_valid_tuples = true;
			else
			{
				/* also invalidate the duplicated page */
				ItemIdSetUnused(PageGetItemId(dpage, lineoff));
			}
		}
	}
	else
	{
		has_valid_tuples = true;
	}
	UnlockReleaseBuffer(buffer);

	/*
	 * If no tuples in this block are visible, we don't need to load
	 * them to xPU device (just wast of memory and bandwidth),
	 * so it shall be reverted from the xcmd-buffer.
	 */
	if (!has_valid_tuples)
	{
		pts->xcmd_buf.len -= BLCKSZ;
		return;
	}
	/* dpage became all-visible also */
	PageSetAllVisible(dpage);
	kds->nitems++;
	kds->block_nloaded++;
}

static bool
__relScanDirectCheckBufferClean(SMgrRelation smgr, BlockNumber block_num)
{
	BufferTag	bufTag;
	uint32_t	bufHash;
	LWLock	   *bufLock;
	Buffer		buffer;
	BufferDesc *bufDesc;
	uint64		bufState;

	smgr_init_buffer_tag(&bufTag, smgr, MAIN_FORKNUM, block_num);
	bufHash = BufTableHashCode(&bufTag);
	bufLock = BufMappingPartitionLock(bufHash);

	/* check whether the block exists on the shared buffer? */
	LWLockAcquire(bufLock, LW_SHARED);
	buffer = BufTableLookup(&bufTag, bufHash);
	if (buffer < 0)
	{
		LWLockRelease(bufLock);
		return true;		/* OK, block is not buffered */
	}
	bufDesc = GetBufferDescriptor(buffer);
	/*
	 * MEMO: PostgreSQL v19 redefined BufferDesc.state as pg_atomic_uint64, from 32bit.
	 */
#if PG_VERSION_NUM < 190000
	bufState = pg_atomic_read_u32(&bufDesc->state);
#else
	bufState = pg_atomic_read_u64(&bufDesc->state);
#endif
	LWLockRelease(bufLock);

	return (bufState & BM_DIRTY) == 0;
}

XpuCommand *
pgstromRelScanChunkDirect(pgstromTaskState *pts,
						  pgstromTaskScanState *ptss,
						  struct iovec *xcmd_iov, int *xcmd_iovcnt)
{
	Relation		relation = ptss->scan_rel;
	SMgrRelation	smgr = RelationGetSmgr(relation);
	XpuCommand	   *xcmd;
	kern_data_store *kds;
	unsigned long	m_offset = 0UL;
	BlockNumber		segment_id = InvalidBlockNumber;
	strom_io_vector *strom_iovec;
	strom_io_chunk *strom_ioc = NULL;
	BlockNumber	   *strom_blknums;
	uint32_t		strom_nblocks = 0;
	uint32_t		kds_src_pathname = 0;
	uint32_t		kds_src_iovec = 0;
	uint32_t		kds_nrooms;
	size_t			sz;

	/* setup kds_head on the first call */
	if (!ptss->kds_head)
	{
		EState	   *estate = pts->css.ss.ps.state;
		TupleDesc	tupdesc = RelationGetDescr(relation);
		size_t		head_sz = estimate_kern_data_store(tupdesc);

		kds = MemoryContextAllocZero(estate->es_query_cxt, head_sz);
		setup_kern_data_store(kds, tupdesc, head_sz, KDS_FORMAT_BLOCK);
		ptss->kds_head = kds;
	}
	/* setup XPU command */
	sz = offsetof(XpuCommand, u.task.data) + ptss->kds_head->length;
	resetStringInfo(&pts->xcmd_buf);
	enlargeStringInfo(&pts->xcmd_buf, sz);
	xcmd = (XpuCommand *)pts->xcmd_buf.data;
	memset(xcmd, 0, offsetof(XpuCommand, u.task.data));
	xcmd->magic = XpuCommandMagicNumber;
	xcmd->tag   = XpuCommandTag__XpuTaskExec;
	xcmd->gpumask = ptss->optimal_gpus;
	xcmd->u.task.scan_relidx = ptss->scan_relidx;
	xcmd->u.task.kds_src_offset = offsetof(XpuCommand, u.task.data);
	kds = __XCMD_GET_KDS_SRC(&pts->xcmd_buf);
	memcpy(kds, ptss->kds_head, ptss->kds_head->length);
	pts->xcmd_buf.len = sz;
	kds_nrooms = (PGSTROM_CHUNK_SIZE -
				  KDS_HEAD_LENGTH(kds)) / (sizeof(BlockNumber) + BLCKSZ);
	kds->nitems = 0;
	kds->usage = 0;
	kds->block_offset = (KDS_HEAD_LENGTH(kds) +
						 MAXALIGN(sizeof(BlockNumber) * kds_nrooms));
	kds->block_nloaded = 0;
	pts->xcmd_buf.len = __XCMD_KDS_SRC_OFFSET(&pts->xcmd_buf) + kds->block_offset;
	Assert(pts->xcmd_buf.len == MAXALIGN(pts->xcmd_buf.len));
	enlargeStringInfo(&pts->xcmd_buf, BLCKSZ * kds_nrooms);
	kds = __XCMD_GET_KDS_SRC(&pts->xcmd_buf);

	strom_iovec = alloca(offsetof(strom_io_vector, ioc[kds_nrooms]));
	strom_iovec->nr_chunks = 0;
	strom_blknums = alloca(sizeof(BlockNumber) * kds_nrooms);

	for (;;)
	{
		while (ptss->heap_block_pos < ptss->heap_block_end &&
			   kds->nitems < kds_nrooms)
		{
			BlockNumber		block_num = ptss->heap_block_pos;
			/*
			 * MEMO: right now, we allow GPU Direct SQL for the all-visible
			 * pages only, due to the restrictions about MVCC checks.
			 * However, it is too strict for the purpose. If we would have
			 * a mechanism to perform MVCC checks without commit logs.
			 * In other words, if all the tuples in a certain page have
			 * HEAP_XMIN_* or HEAP_XMAX_* flags correctly, we can have MVCC
			 * logic in the device code.
			 */
			if (VM_ALL_VISIBLE(relation, block_num, &ptss->heap_vm_buffer) &&
				__relScanDirectCheckBufferClean(smgr, block_num))
			{
				/*
				 * We don't allow GPU Direct SQL across multiple heap
				 * segments (for the code simplification). So, once
				 * relation scan is broken out, then restart with new
				 * KDS buffer.
				 */
				unsigned int	fchunk_id;

				if (segment_id == InvalidBlockNumber)
					segment_id = block_num / RELSEG_SIZE;
				else if (segment_id != block_num / RELSEG_SIZE)
					goto out;

				fchunk_id = (block_num % RELSEG_SIZE) * PAGES_PER_BLOCK;
				if (strom_ioc != NULL && (strom_ioc->fchunk_id +
										  strom_ioc->nr_pages) == fchunk_id)
				{
					/* expand the iovec entry */
					strom_ioc->nr_pages += PAGES_PER_BLOCK;
				}
				else
				{
					/* add the next iovec entry */
					strom_ioc = &strom_iovec->ioc[strom_iovec->nr_chunks++];
					strom_ioc->m_offset  = m_offset;
					strom_ioc->fchunk_id = fchunk_id;
					strom_ioc->nr_pages  = PAGES_PER_BLOCK;
				}
				kds->nitems++;
				strom_blknums[strom_nblocks++] = block_num;
				m_offset += BLCKSZ;
			}
			else
			{
				__relScanDirectCachedBlock(pts, ptss, block_num);
			}
			ptss->heap_block_pos++;
		}
		if (kds->nitems >= kds_nrooms)
		{
			/* ok, we cannot load more pages in this chunk */
			break;
		}
		else if (pts->br_state)
		{
			if (!pgstromBrinIndexNextChunk(pts, ptss))
			{
				pts->curr_scan_rel++;
				break;
			}
		}
		else
		{
			/* full table scan */
			uint32_t	required = kds_nrooms - kds->nitems;

			ptss->heap_block_pos = pg_atomic_fetch_add_u64(&ptss->dsm->scan_block_count,
														   required);
			ptss->heap_block_end = ptss->heap_block_pos + required;
			if (ptss->heap_block_end > ptss->dsm->scan_block_nums)
				ptss->heap_block_end = ptss->dsm->scan_block_nums;
			if (ptss->heap_block_pos >= ptss->dsm->scan_block_nums)
			{
				pts->curr_scan_rel++;
				break;
			}
		}
	}
out:
	Assert(kds->nitems == kds->block_nloaded + strom_nblocks);
	pg_atomic_fetch_add_u64(&ptss->dsm->npages_buffer_read,
							kds->block_nloaded * PAGES_PER_BLOCK);
	kds->length = kds->block_offset + BLCKSZ * kds->nitems;
	if (kds->nitems == 0)
		return NULL;

	if (strom_nblocks > 0)
	{
		memcpy(&KDS_BLOCK_BLCKNR(kds, kds->block_nloaded),
			   strom_blknums,
			   sizeof(BlockNumber) * strom_nblocks);
	}
	Assert(kds->nitems == kds->block_nloaded + strom_nblocks);

	if (strom_iovec->nr_chunks > 0)
	{
		kds_src_pathname = pts->xcmd_buf.len;
		appendStringInfoString(&pts->xcmd_buf, ptss->heap_pathname);
		if (segment_id > 0)
			appendStringInfo(&pts->xcmd_buf, ".%u", segment_id);
		appendStringInfoChar(&pts->xcmd_buf, '\0');

		sz = offsetof(strom_io_vector, ioc[strom_iovec->nr_chunks]);
		kds_src_iovec = __appendBinaryStringInfo(&pts->xcmd_buf,
												 (const char *)strom_iovec, sz);
	}
	else
	{
		Assert(segment_id == InvalidBlockNumber);
	}
	xcmd = (XpuCommand *)pts->xcmd_buf.data;
	xcmd->u.task.kds_src_pathname = kds_src_pathname;
	xcmd->u.task.kds_src_iovec = kds_src_iovec;
	xcmd->length = pts->xcmd_buf.len;

	xcmd_iov[0].iov_base = xcmd;
	xcmd_iov[0].iov_len  = xcmd->length;
	*xcmd_iovcnt = 1;

	return xcmd;
}

void
pgstrom_init_relscan(void)
{
	/* nothing to do */
}
